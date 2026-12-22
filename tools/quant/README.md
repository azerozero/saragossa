# Sensitivity-based mixed quantization

Python tools that produce the mixed 3/4-bit quantizations published for this
engine, and measure their quality. They are companions to the Rust engine: they
build weights, they do not run them.

| File | Role |
|---|---|
| `mixed_quant.py` | Allocates two bit widths per layer according to sensitivity, writes an MLX model |
| `kl_eval.py` | Measures KL(bf16 ‖ quantized) and top-1 agreement, with teacher forcing (port: `saragossa kl-eval`) |
| `test_allocation.py` | Tests of the allocation logic, with no MLX dependency |
| `convert_ls.py` | Re-quantizes to affine gs64 (3/4/5/6/8 bits, following the template) by least squares, optionally weighted by the imatrix |
| `gptq.py` | Second-order quantization, full Hessian per module/expert, same widths and format as the template |
| `gptq_capture.py` | Collects Hessians in bounded batches, sorted or unsorted MoE routing |
| `test_gptq.py` | Stdlib self-tests and CPU tests of GPTQ, MoE, GatedDeltaNet and a miniature checkpoint |
| `opt_quant.py` | Per-group scale and bias fit used by `convert_ls.py` |
| `imatrix.py` | BF16 capture of E[x²] per input channel, independent corpus |
| `sensitivity.py` | Calibrated 3/4/5/6/8-bit allocation under a real budget, called by `mixed_quant.py` |
| `test_quant.py` | Stdlib self-tests and optional MLX CPU check on small tensors |
| `tokenizer_sidecar.py` | Copies the source `tokenizer.json` verbatim and rejects a pre-tokenizer regex rewritten by transformers (`test_tokenizer_sidecar.py`) |
| `chat_kl.py` | KL in chat mode against the official bf16 weights (transformers reference, mlx-lm candidate); `--prompts`, per-prompt `--json`, `--full-vocab`, `--reverse` |
| `prompt_sets.py` | Frozen sets `sets/selection.json` and `sets/validation.json` (blind), disjointness and SHA-256 |
| `paired.py` | Paired per-prompt differences, 95% bootstrap CI, 2×2 factorial design (port: `saragossa paired`) |
| `audit_bytes.py` | Language and total bpw from the safetensors headers, rejection beyond a limit |

## Native conversion, without Python

`saragossa convert` does the same affine gs64 quantization directly from the
official BF16 HF checkpoint, without MLX or a template:

```bash
saragossa convert Qwen3.8-27B-BF16 Qwen3.8-27B-u4          # u4, least squares
saragossa convert SRC DST --bits 8                          # u8
saragossa convert SRC DST --minmax                          # bf16 min-max only
saragossa convert SRC DST --keep-8bit self_attn --keep-bf16 lm_head
```

With `--imatrix FILE` (format of `imatrix.py`), the least squares minimize
`Σ_j E[x_j²]·(w_j − ŵ_j)²` per group; the best of min-max, MLX grid and
weighted fit is kept by weighted error. The embedding and the MTP head stay
on the uniform fit, like the fused MoE expert stacks, which `--bits-for`
does not reach either; any other linear layer without a vector is rejected.
All-equal weights give exactly the unweighted fit, but not the conversion
without imatrix (dummy importance below). `--bits-for pattern=N,…`
(2, 3, 4, 5, 6 or 8 bits, first match) is used for mixed recipes. Measured
recipes: [docs/perf/convert-recettes.md](../../docs/perf/convert-recettes.md).
Each group also tries a "zero grid" (bias −k·s, k integer), kept
only if it reduces the error. Without imatrix, columns whose mean |w|
is below 0.1 times the median over columns (at most 16 per row block)
get a dummy importance of 1e4: the weights-only signature of
super-activations with near-zero weights. `--audit-report FILE.json` lists, per
tensor, the columns that carry more than 10% of the `E[x²]·δ²` error (with
imatrix) and these small columns (ranked over the whole tensor, not per block).

Limits of the dummy importance:

- it exists only without `--imatrix`: an imatrix of 1 gives the uniform fit,
  hence a different output than without imatrix; the tensors exempted by
  `--imatrix` (embedding, MTP) stay on the uniform fit;
- it is decided per read block (2²⁴ elements, i.e.
  `2²⁴ / columns` rows), only on a block of at least 256 rows and
  1 to 16 small columns: protection therefore depends on the blocking. A last
  block of fewer than 256 rows gets none, and beyond 65,536 columns
  no block reaches 256 rows.

Mistral-7B v0.3 u4 ablation (mean KL against bf16, `kl_mlx.py`, script outside the repo): base 0.188,
zero grid alone 0.1887, grid + dummy importance 0.169, `--imatrix`
0.120 (0.126 before this change). NOTE: the 0.120 with imatrix has to be redone
with the final code (merge of the up-to-date imatrix branch); not remeasured.
Without imatrix, the gain therefore comes from the dummy importance. With imatrix, the
measurement does not separate the share of the zero grid. Qwen3.8-27B: 0.0323 → 0.0318 (95% CI contains zero).

Publishable calibration corpus: `calib_corpus.py` (train splits of
no_robots and aya_dataset), disjointness checked by `calib_disjoint.py`.

Contract of the MLX conversions: every rank-2 BF16 `.weight` matrix whose
width is a multiple of 64 is quantized, embeddings and `lm_head` included;
norms, `A_log`, `dt_bias`, `conv1d` and the vision tower stay bf16; the MoE router
and `shared_expert_gate` use 8 bits. The `--keep-*` patterns are
substrings of the HF name. The `mtp.*` head is kept (mlx-community conversions
remove it), always in u4 (the MTP loader only accepts u4
or bf16), and gathered in a single shard: MTP starts without a sidecar. Raw HF names and layouts are kept, a tensor is read in blocks of
~64 MB, output is deterministic, per-shard resume is refused if a source shard changed
(size or sha256); `tokenizer.json` is copied
byte for byte. MoE experts are not yet supported (explicit rejection).

Without `--imatrix`, `mixed_quant.py --target-bpw` ranks in weight space
(size · ‖ΔW‖²/‖W‖² of the uniform fit, no corpus). `convert_ls.py --uniform-fit`
fills an imatrix template without weighting. Results of the ≤ 4.2 bpw campaign:
[docs/perf/archive/quant-campagne-42bpw.md](../../docs/perf/archive/quant-campagne-42bpw.md).

### Mistral-7B v0.3: LS loses against `mx.quantize`

The top-64 KL is measured in mlx-lm against the f32 reference `kld/mistral7b` over 2048 positions. saragossa finds the same value, within 2e-4.

- **Finding.** The LS u4 from `convert` gives 0.188, against 0.175 for `mlx_lm.convert` q4, at the same 4.50 bpw.
- **Probable cause.** Moving only the module `layers.1.mlp.down_proj` to 8 bits drops the KL from 0.188 to 0.156: this module carries a large share of the gap. In this module, input column 7310 is a super-activation: its E[x²] is 2290, against about 2e-5 elsewhere, and it carries 89% of the module's E[x²]·δ² error (0.325 out of 0.365, against 0.089 for MLX). Its weights are near zero. The link between this weighted error and the KL is not measured directly.
- **Hypothesis explaining the MLX advantage.** Its grid contains an exact zero (bias = q0·s), and 3921 of these 4096 weights come back exactly to 0. Our LS moves the bias: only 680 come back to 0, and the others pick up noise that the super-activation could amplify.
- **Exact edge for super-weights is not enough.** Forcing the exact edge for groups above 50× the row median (9 groups of the module) leaves the KL at 0.1883 and the module's weighted error unchanged. This experiment is kept off main.
- **Recipes**, with `--bits-for` and `--imatrix` from the `feat/convert-imatrix` branch:

  | recipe | bpw | KL |
  |---|---|---|
  | `--bits-for layers.1.mlp.down_proj=8` | 4.53 | 0.156 |
  | `--imatrix` | 4.50 | 0.126 |
  | `--imatrix --bits-for v_proj=8` | 4.57 | 0.112 |

  The imatrix is captured with `imatrix.py`, which accepts models without the `language_model.` prefix.

Limits: each KL is a single measurement on a single corpus of 2048 positions, with no paired CI; the diagnostic scripts are not in the repo.

Unmeasured lead: an LS candidate with "exact zero" (constraint b = −k·s) for columns with abnormally small |w|, as a corpus-free recipe.

## Qwen3.8-27B: GPTQ alternative at 4.2 bpw

GPTQ collects `H = XᵀX / N` on the BF16 inputs, then quantizes column by
column, compensating the error in the remaining columns with the upper
factor of `H⁻¹`. The normalization by N does not change this compensation.
No backpropagation: GatedDeltaNet layers stay compatible.
The extraction, the text/chat mix and the rejection of reserved `PROMPTS` are
those of `imatrix.py`.

With `mlx` and `mlx-lm` compatible with `qwen3_5` in the Python environment,
from the root (and destinations that do not exist yet):

```bash
MODEL_ROOT="/path/to/models"
SRC="$MODEL_ROOT/Qwen3.8-27B-BF16"
CALIB="/path/to/independent-corpus.txt"  # at least 65,536 tokens
IMATRIX="$MODEL_ROOT/qwen38-imatrix.safetensors"
TEMPLATE="$MODEL_ROOT/Qwen3.8-27B-imatrix42-template"
DST="$MODEL_ROOT/Qwen3.8-27B-GPTQ42"

python3 -I -B tools/quant/test_gptq.py
python3 -I -B tools/quant/test_gptq.py --mlx-cpu

# Skip this collection if an imatrix of the same provenance already exists.
python3 -I -B tools/quant/imatrix.py --model "$SRC" --calib "$CALIB" \
    --out "$IMATRIX" --samples 128 --length 512 --chat
python3 -I -B tools/quant/mixed_quant.py --input "$SRC" --output "$TEMPLATE" \
    --imatrix "$IMATRIX" --base-bits 3 --target-bpw 4.2 \
    --high-bits 6 --force-high 'embed|lm_head'
python3 -I -B tools/quant/gptq.py --src "$SRC" --template "$TEMPLATE" --dst "$DST" \
    --calib "$CALIB" --samples 128 --length 512 --chat \
    --dampening 0.01 --act-order --hessian-memory-mib 2048
```

The budget is that of `mixed_quant.py`: **at most 4.2 language bpw**, with
scales/biases and unquantized tensors included. GPTQ keeps exactly the
widths, shapes, dtypes and index files of the template. The imatrix is used here
only for the allocation; GPTQ recomputes the full Hessians from the corpus.
`allocation.json` remains the report of the template's LS allocation, not a measure
of GPTQ quality. `gptq.json` records the SHA-256 of the corpus, the parameters, the
number of rows observed per expert and the LS/GPTQ errors on the calibration.

`--dampening` adds a strictly positive fraction of the mean of the
diagonal to H (default 0.01). Channels that are never activated are regularized before
inversion. `--act-order`, off by default, visits columns by decreasing
energy; the BF16 LS grids of the **original 64-column groups**
stay fixed. The codes are put back in the original order before packing,
without `g_idx`, activation permutation or any new kernel on the MLX/saragossa side.
`--block-size` (128 by default) groups out-of-block compensations into a matmul.

For each row, the packed GPTQ result is compared with the uniform LS fit
and the one weighted by `diag(H)`, on the full error `eᵀHe`. The best is kept,
which protects the calibration error, without guaranteeing the KL on other
texts. Embeddings, whose input is an identifier, use the uniform LS fit.
The CPU tests also check an improvement of the raw GPTQ candidate,
before any LS fallback, on correlated activations in 3/4/5/6/8 bits.

Each expert has its own Hessian, built only from the
activations routed to it, including those of `down_proj` and after
mlx-lm's token sorting. A module or expert that is never observed makes the
conversion fail: widen the corpus. No implicit shared or uniform Hessian.
Experts exposed as individual linear layers are captured separately too.

The `--hessian-memory-mib` budget bounds the **H accumulators**, not the total
memory. A matrix needs `4 × columns²` bytes; the BF16 model, the activations,
the CPU factorization copies and the working weights come on top. An H that
exceeds this budget is rejected. Each batch re-reads all the excerpts in BF16
forward with a blank recurrent state; reducing the budget increases the number of
passes. The intermediate quantized matrices are stored temporarily
on disk, next to the destination; plan for that space as well as for the final
checkpoint. The destination only appears after complete success.

The tests load no external model: 6×128 matrices, small experts,
a small GatedDeltaNet and a miniature checkpoint reloaded with the MLX modules.
On MLX 0.32, the BF16 MoE CPU fixture temporarily converts the operands of
`gather_mm` to f32, the only precision of this CPU kernel; the real SwitchGLU routing
is also tested directly in f32, sorted and unsorted. The real conversion keeps
mlx-lm's BF16 forward on the default device. No 27B result or
KL gain of this recipe is claimed.

## Qwen3.8-27B: imatrix recipe at 4.8 bpw

Experimental recipe, **no KL gain measured yet**. Goal: beat
Jundot/Qwen3.8-27B-oQ4e-mtp (chat KL 0.0164, same top-1 94.66%, 4.84 language
bpw), against mix46 ≈ 0.021 and u4ls ≈ 0.031 at 4.5 bpw. The corpus must
be independent of the eight `PROMPTS` of `chat_kl.py`: their presence is rejected
before loading, after splitting and after applying the chat template,
including after normalization of case, whitespace and punctuation. This check
does not detect paraphrases or semantic contamination of the corpus.

From the repository root, with `mlx`, `mlx-lm`, `torch` and `transformers`
compatible with `qwen3_5` in the active Python environment:

```bash
MODEL_ROOT="$HOME/workspace/ai_model"
SRC="$MODEL_ROOT/Qwen3.8-27B-BF16"
CALIB="/path/to/independent-corpus.txt"  # to be provided, at least 65,536 tokens
IMATRIX="$MODEL_ROOT/qwen38-imatrix.safetensors"
REF="$MODEL_ROOT/qwen38-chatref.json"

python3 -I -B tools/quant/test_quant.py
python3 -I -B tools/quant/test_quant.py --mlx-cpu  # small tensors, no external weights
python3 -I -B tools/quant/imatrix.py --model "$SRC" --calib "$CALIB" \
    --out "$IMATRIX" --samples 128 --length 512 --chat

# B: raw imatrix, 4/5/6/8 allocation at 4.8 bpw (default).
python3 -I -B tools/quant/mixed_quant.py --input "$SRC" \
    --output "$MODEL_ROOT/Qwen3.8-27B-imatrix48-B-template" \
    --imatrix "$IMATRIX" --target-bpw 4.8 --high-bits 6 --force-high 'embed|lm_head'
python3 -I -B tools/quant/convert_ls.py --src "$SRC" \
    --template "$MODEL_ROOT/Qwen3.8-27B-imatrix48-B-template" \
    --imatrix "$IMATRIX" --dst "$MODEL_ROOT/Qwen3.8-27B-imatrix48-B"

# C: same budget, fit and allocation with imatrix/amplitude blend.
python3 -I -B tools/quant/mixed_quant.py --input "$SRC" \
    --output "$MODEL_ROOT/Qwen3.8-27B-imatrix48-C-template" \
    --imatrix "$IMATRIX" --imatrix-blend --target-bpw 4.8 \
    --high-bits 6 --force-high 'embed|lm_head'
python3 -I -B tools/quant/convert_ls.py --src "$SRC" \
    --template "$MODEL_ROOT/Qwen3.8-27B-imatrix48-C-template" \
    --imatrix "$IMATRIX" --imatrix-blend --dst "$MODEL_ROOT/Qwen3.8-27B-imatrix48-C"

python3 -I -B tools/quant/chat_kl.py ref --model "$SRC" --out "$REF"
python3 -I -B tools/quant/chat_kl.py eval --model "$MODEL_ROOT/Qwen3.8-27B-imatrix48-B" --ref "$REF"
python3 -I -B tools/quant/chat_kl.py eval --model "$MODEL_ROOT/Qwen3.8-27B-imatrix48-C" --ref "$REF"
python3 -I -B tools/quant/chat_kl.py eval \
    --model "$MODEL_ROOT/Qwen3.8-27B-oQ4e-mtp-Jundot" --ref "$REF"
```

If the imatrix already exists, reuse the file and its provenance without rerunning
`imatrix.py`: only the four B/C commands are needed for production.
The destinations must be new. Reuse the same `REF` for all
candidates (8 greedy answers, 192 tokens maximum, top-64 KL + remainder).
Keep the corpus, its SHA-256 recorded in the imatrix, the library
versions and `allocation.json`. The template is a real min-max MLX checkpoint
with one `config.json.quantization` entry per module; plan for
the space of the template and the final candidate.

`--chat` wraps every other excerpt; the disjoint excerpts are spread across
the corpus, with no shared cache. The chat template tokens come on top of
the 512 tokens and count in E[x²]. The forward uses the BF16 weights,
except for the exceptions provided by mlx-lm, notably `A_log`.

The fit minimizes Σ E[x_j²] (W_quant − W)², keeping the best group between
min-max and the fit after BF16 rounding. The path without `weight` keeps
the original 4/8-bit operations. The allocation measures this total error
after the fit in **3/4/5/6/8 bits**, then promotes in steps **3→4→5→6→8**,
at the best gain per extra bit. A step with no gain is rejected, even
if a later width would improve the score. It is a greedy method, with no
guarantee of a global optimum. The real budget includes the
0.5 bpw of gs64 scales/biases, the unquantized language tensors and the
pinned ones; vision and MTP removed by mlx-lm do not count. It is checked
before saving and recorded in `allocation.json`.

In this mode, `--high-fraction` is ignored, `--base-bits` is **4 by default**
and sets the starting width. `--low-bits`, if explicit, must equal it.
`--base-bits` must be less than or equal to `--high-bits`, and
`--high-bits` sets the minimum of `--force-high` (6 by default, 5 or 8 possible).
The gate/up/down expert trios stay uniform, even if only one member
is pinned; `--moe` enables the original structural regex. An
infeasible budget is rejected. The embedding receives a one-hot input: without measured
frequencies, each token has probability **1/vocab**, summing to 1. Its score is
therefore `sum((W_quant-W)²) / vocab`, including when the scan splits the table
into blocks; it no longer grows artificially with the vocabulary. Any
linear layer without a valid vector is rejected.

### 3-bit base: 4.2 bpw budget

To aim below the **4.5 effective bpw of u4**, start from 3 bits with
`--base-bits 3`. With the imatrix already captured, from the repository root:

```bash
MODEL_ROOT="$HOME/workspace/ai_model"
SRC="$MODEL_ROOT/Qwen3.8-27B-BF16"
IMATRIX="$MODEL_ROOT/qwen38-imatrix.safetensors"
TEMPLATE="$MODEL_ROOT/Qwen3.8-27B-imatrix42-template"
DST="$MODEL_ROOT/Qwen3.8-27B-imatrix42"

python3 -I -B tools/quant/mixed_quant.py --input "$SRC" --output "$TEMPLATE" \
    --imatrix "$IMATRIX" --target-bpw 4.2 --base-bits 3 \
    --high-bits 6 --force-high 'embed|lm_head'
python3 -I -B tools/quant/convert_ls.py --src "$SRC" --template "$TEMPLATE" \
    --imatrix "$IMATRIX" --dst "$DST"
```

The budget is a ceiling: promotions apply to whole modules,
so `allocation.json.actual_bpw` can be below 4.2. Scales,
biases, fixed tensors and pinned modules are included. The report also
keeps `base_bits`. The 3-bit codes are packed as a contiguous little-endian
stream, 32 codes in 3 u32 words, validated against MLX on CPU.

`convert_ls.py` reads only the checkpoint headers, then the source
weights by mmap and in blocks of 256 rows (`--block-rows`). The 64-groups
and the blend rows stay whole. The `opt_quant.fit` computation is
unchanged; the quantized payloads are written directly at the offsets of the
template shards, including for a module spread across several shards.
Unquantized tensors are copied byte for byte. Only the accumulation order
of the global RMSE diagnostic changes.

The conversion refuses an existing destination and stops below 30 GiB free
(`--min-free-gib`). An interruption leaves `.partial` shards to delete
before starting over; they are not a usable checkpoint. No
loading of the whole model or accumulation of outputs is needed.
`--workers N` fits up to N independent blocks of the same tensor
in parallel on CPU. The queue is bounded to N blocks; memory grows
proportionally to N. Each process writes a distinct range and the
diagnostic is accumulated in row order. The default stays one process.
Tests of the stream, fused experts and SHA-256 payloads on CPU:

```bash
python3 -I -B tools/quant/test_tensor_stream.py
python3 -I -B tools/quant/test_tensor_stream.py --mlx-cpu
```

The quality target is **KL < 0.031 (u4ls)**; it is not yet measured
for this recipe. The weighted error used by the allocation does not guarantee
the KL. Compare the candidate with `chat_kl.py eval` on the same BF16
reference as u4ls before concluding on a gain.

### Imatrix/amplitude blend

`--imatrix-blend` is optional and must be passed to **both stages**, scan
and conversion. For each element of a linear layer it applies:

```text
sigma2_i = mean_j(W_ij²)               # whole row, not a 64-group
importance_ij = imatrix_j * sqrt(sigma2_i + W_ij²)
```

This blend, inspired by llama.cpp, brings the weight amplitude into the
activation importance. The fit, the choice of the best group after BF16
rounding and the allocation scores all use these per-element weights. The
RMSEs are normalized by their sum; the report gives back the unnormalized
total error. The embedding keeps its uniform frequency without blend.
Without the option, the raw imatrix remains the default. `allocation.json` records
the widths, `imatrix_blend`, the metric and the separate score of the embedding;
the converter rejects a blend mode different from that of the template's report.
Compare B/C with the same imatrix and the same KL reference: no gain from the
blend is assumed before this measurement.

For the 64-layer dense Qwen, the expected names are
`language_model.model.layers.N.linear_attn.in_proj_{qkv,z,a,b}` and `out_proj`,
`self_attn.{q,k,v,o}_proj`, `mlp.{gate,up,down}_proj`, then
`language_model.lm_head`: normally **497 vectors**. They are discovered
through `named_modules()` and intercepted by class, with no renaming. Check
these names against the installed version of [qwen3_5 in mlx-lm](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/qwen3_5.py);
a module that is never called makes the capture fail. The diagonal proxy ignores
correlations and SSM amplification; in MoE, the vector is shared across
experts, with no weighting by routing frequency. The KL gain and the 27B
capture remain to be measured. The stdlib self-tests cover contiguous LE packing
of 5/6 bits; `test_quant.py --mlx-cpu` checks the words against `mx.quantize`,
the restitution by `mx.dequantize`, the raw/blend 4/5/6/8 fits, the
embedding score over several blocks and a complete miniature conversion.
These CPU tests prove neither the 27B quality nor the engine performance.

## Historical method without calibration

For each linear layer, the relative error of the low width is measured:

```text
rel_err(W) = ‖W − dequant(quant(W))‖_F / ‖W‖_F
```

Layers are ranked by decreasing error and promoted to the high width
until a parameter budget is exhausted. No calibration data
is involved, so the result is deterministic and reproducible.

On hybrid GatedDeltaNet/SSM architectures, this weight-space ranking
beats the activation-weighted ranking (imatrix style): the recurrent
gate projections are systematically under-protected by input-activation
proxies. Measured on the 27B: KL 0.065 against 0.18 to 0.20
for three imatrix variants at equal bpw. Gradient methods (DWQ) do not
apply here, since MLX has no backpropagation on the SSM
operators.

Two structural safeguards matter as much as the ranking:

- `--force-high` pins, outside the budget, whatever propagates its error. The default
  follows the architecture: in dense models only `embed` and `lm_head` are outside the budget,
  while `--moe` adds the SSM recurrence, the router, the shared
  experts and full attention. Applying the MoE recipe to a dense model
  pins more than half of the parameters and raises the bpw with nothing
  signaling it (measured on a 0.6B: 55.7% pinned, 4.35 bpw instead of
  4.06).
- `--moe` decides **per layer trio** (`gate`/`up`/`down` together). The fused
  expert kernels require identical widths; a mismatched trio
  loses any fast path. Measured: 10 mismatched layers out of 40
  dropped decoding from ≥140 to 95 tok/s, without any visible
  error.

## Prerequisites

```bash
pip install mlx mlx-lm
```

Apple Silicon required. Plan for the disk space of the source bf16 model (~52 GB
for a 27B, ~67 GB for a 35B) and as much unified memory as possible:
`mixed_quant.py` loads the whole model before rewriting it.

## Reproducing the published models

First fetch the reference bf16 model from Hugging Face. The
commands below run from this directory (`tools/quant/`):

```bash
# Dense 27B, mixed 3/4 bits -> 3.85 bpw, 12 GB
# 0.25 is the value of the published model (9.5% pinned + 25.2% promoted = 34.6%).
python3 mixed_quant.py \
    --input Qwen3.6-27B-bf16 --output Qwen3.6-27B-mixed34 \
    --low-bits 3 --high-bits 4 --high-fraction 0.25

# MoE 35B-A3B: per-trio decision, structural safeguards -> 3.85 bpw, 16 GB
# 0.28 is the value of the published model (7.1% pinned + 27.9% promoted).
python3 mixed_quant.py \
    --input Qwen3.6-35B-A3B-bf16 --output Qwen3.6-35B-A3B-mixed34 \
    --low-bits 3 --high-bits 4 --high-fraction 0.28 --moe
```

The second produces 12 expert layers in 4 bits out of 40, the split announced on
the model card.

`--high-fraction` is a budget **excluding pinned modules**: the share promoted by
sensitivity, to which the share of `--force-high` is added. The total share in
high width is therefore the sum of the two, and it is the one reported by the summary
line the script prints.

This convention explains an apparent gap with the 27B card, which announces
a "30% parameter budget": the original script counted `embed` and
`lm_head` **inside** the budget, so that 0.30 produced 34.6% of
parameters in 4 bits. Here the pinned ones are outside the budget, so `0.25 + 9.5%`
gives the same 34.6% and the same model. The two figures describe the same
quantization under two different conventions.

Then measure the gap to bf16:

```bash
python3 kl_eval.py \
    --reference Qwen3.6-27B-bf16 --candidate Qwen3.6-27B-mixed34
```

Expected values: KL ≈ 0.065 for the 27B, ≈ 0.162 for the 35B-A3B. Interpretation
guidelines: KL < 0.05 excellent, < 0.15 good, > 0.3 notable degradation;
a top-1 agreement > 0.95 is close to lossless.

The prompt set is frozen in `kl_eval.py` so that two runs stay
comparable. Replacing it via `--prompts` changes the absolute values, not
only their noise: only compare measurements from the same set.

## Gemma 4 26B-A4B: 8-bit attention

The checkpoint `mlx-community/gemma-4-26b-a4b-it-4bit` (attention, experts and
embeddings in 4 bits; dense MLP and router in 8) loses clearly against the Google
bf16 weights. Measured in chat mode with `chat_kl.py`: 8 greedy answers of
at most 192 tokens generated by transformers bf16, top-64 per position, KL on
the top-64 + remainder partition (1,505 positions). Raw text is not suitable:
on a Sherlock Holmes excerpt preceded by BOS, the official weights in
transformers 5.22.2 have a perplexity of about 10⁵, on CPU as on MPS,
even though they answer correctly in chat.

Each "+ …" row modifies a single group of modules relative to the
mlx-community checkpoint; the rows do not accumulate.

| variant (mlx-lm) | KL | same top-1 | size |
|---|---|---|---|
| Google bf16 weights (mlx/transformers floor) | 0.0037 | 99.1% | bf16 |
| mlx-community 4 bits | 0.134 | 92.0% | 13.5 GiB |
| + embeddings 8 bits | 0.129 | 92.6% | 13.8 GiB |
| + k/v 8 bits | 0.083 | 93.4% | 13.6 GiB |
| + attention 8 bits | 0.046 | 95.1% | 14.0 GiB |
| + unquantized attention | 0.046 | 95.2% | 15.0 GiB |
| + experts 8 bits | 0.107 | 92.2% | 24.1 GiB |
| attention and embeddings 8 bits (q4a8) | 0.041 | 95.4% | 14.3 GiB |
| q4a8 + `convert_ls.py` | **0.034** | **96.0%** | 14.3 GiB |

In the Rust engine, q4a8 + least squares gives KL 0.031 and 96.2% top-1,
against 0.132 and 91.7% on the mlx-community checkpoint. Least squares
alone on the mlx-community checkpoint change nothing (KL 0.137, within noise): the dominant
error comes from the attention width, not from rounding. Cost in
decode, ABBA A/B over 5 blocks (1,024-token prompt, 256 generated, M5 Max):
18.35 against 18.95 tok/s, i.e. −3.2%.

```bash
python3 mixed_quant.py --input gemma-4-26B-A4B-it --output gemma4-q4a8-minmax \
    --low-bits 4 --high-bits 8 --high-fraction 0 \
    --force-high 'self_attn|embed_tokens|\.mlp\.|router'
python3 convert_ls.py --src gemma-4-26B-A4B-it --template gemma4-q4a8-minmax \
    --dst gemma4-q4a8-ls
python3 chat_kl.py ref --model gemma-4-26B-A4B-it --out chatref.json  # transformers
python3 chat_kl.py eval --model gemma4-q4a8-ls --ref chatref.json
```

`convert_ls.py` follows the width of each template tensor (3, 4, 5, 6 or 8 bits) and
splits the fused `gate_up_proj` experts of the Google weights like mlx-lm.

## KL reference of the Rust engine

With the `metal,devtools` features (on by default), on two local models:

```bash
saragossa run /path/to/reference --prompt "Bonjour" --max-tokens 32 --kl-record /tmp/kl-ref
saragossa run /path/to/candidate --kl-compare /tmp/kl-ref
```

The same options work with `--model-dir` in place of `run`.
`--kl-record` and `--kl-compare` are mutually exclusive. No download: the model
is local. The output directory must be new; it contains `ref.json`
(version 1, prompt, forced greedy tokens, dimensions, fingerprints and transformations)
and `ref.bin` (f32 little-endian log-softmax, matrix `[n, vocab]`). Row `i`
predicts `forced_ids[i]` after the prompt and `forced_ids[..i]`. Only the last
prefill position is evaluated, then the `n−1` resident GPU decode steps.
The recording does exactly `--max-tokens` steps, including after EOS.

The logits are taken after softcapping, before temperature/top-k/top-p; these
sampling options do not affect the diagnostic. The decode KV is f32.
The comparison re-reads the prompt and the recorded tokens, and rejects the resident
decode fallback, unknown versions, differing vocabularies and truncated
files. The JSON is capped at 1 MiB, the binary at 256 MiB and sequences at
65,536 tokens. The SHA-256 fingerprint of the config and that of a weight sample
(executed embeddings first/middle/last and final norm) are informative: they are
neither proof of the identity of all weights nor a check of the tokenizer.
Keep the same vocabulary and the same token/id mapping across models.

`--kl-compare` writes one JSON line: `kl_mean`, `kl_max` in nats,
`top1_agreement`, `forced_delta_p_mean` (signed gap, candidate minus reference),
`forced_delta_p_max` (absolute maximum), `forced_abs_delta_p_mean` (absolute mean
of the forced token) and `mean_abs_delta_p` (absolute mean over the `[n, vocab]` entries). The f32 log-probabilities on both sides are
renormalized in f64 for the metrics. The KL covers the whole vocabulary;
this format is specific to the engine, with no llama.cpp binary compatibility.

## Rust ports of `paired.py` and `kl_eval.py`

With the `devtools` feature (on by default):

```bash
saragossa paired diff CANDIDATE.json REFERENCE.json [--metric kl_mean]
saragossa paired factorial A0F0.json A0F1.json A1F0.json A1F1.json
saragossa kl-eval --reference MODEL-bf16 --candidate MODEL-quantized [--prompts F] [--backend cpu|metal]
```

`paired` reads the same JSON (`chat_kl.py eval --json`) and returns the same JSON
as `paired.py`: MT19937 generator of `random.Random(0)`, compensated sums
like Python ≥ 3.12 `sum()`. On the fixture of
`src/devtools/paired.rs`, the output is byte-for-byte identical to
`python3.13 paired.py`. Python 3.9 sums without compensation and differs in the
last ULP. A non-finite value is rejected at load time.

`kl-eval` keeps the frozen prompts, tokenization with special tokens and the
formula `Σ p·(ln(p+1e-9) − ln(q+1e-9))`, computed in f64 instead of MLX f32.
The logits come from the engine's batched prefill and not from mlx-lm: end-to-end
parity on a real model is not yet measured. `paired.py` and
`kl_eval.py` remain the reference until then. Chunked prefill
(`SARAGOSSA_RUST_PREFILL_CHUNK`) is rejected. The reference's f32 `[T, V]` logits stay
in memory for all prompts (4·V·ΣT bytes, ~120 MB for the frozen set
with V = 248k); those of the candidate are compared then freed prompt by prompt.

## Models published with these tools

- [Qwen3.6-27B-mixed-3-4bit-3.85bpw-mlx](https://huggingface.co/destynova002/Qwen3.6-27B-mixed-3-4bit-3.85bpw-mlx)
- [Qwen3.6-35B-A3B-mixed-3-4bit-3.85bpw-mlx](https://huggingface.co/destynova002/Qwen3.6-35B-A3B-mixed-3-4bit-3.85bpw-mlx)

## Tests

```bash
python3 -I -B test_allocation.py
python3 -I -B test_quant.py
```

The tests cover the ranking, the budget, the pinned layers and
the MoE trio invariant. They do not import `mlx`, so they run on
any machine.
