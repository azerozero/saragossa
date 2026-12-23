# Qwen3.8-Flash-Next: q4e8 loader and f32 CPU reference

Step 1 of the `qwen4_exp` port. The loader (`src/qwen_loader/qwen4_exp.rs`)
reads the output of `convert-qwen4exp`. The f32 CPU reference
(`src/qwen4_exp/`) transcribes the transformers 5.20.2 modules (`sdpa`) layer
by layer.

It is a **reference without cache**: a single pass over the whole sequence.
Incremental decode, chunked prefill and the Metal path will come with the
resident path.

## What the reference implements

- **Gated residual.**
  - Norm grouped per `hidden`, with a `1 + w` gain.
  - Mixing weights `a = σ(W_up·SiLU(W_down·n/hc))` and branch input
    `x = mean_flux(a ⊙ n)`.
  - Injection `2σ(W_inject·n/hc)` on the unnormalized residual.
  - The final mixer does no injection, and no norm is added before the
    lm_head.
- **Gated DeltaNet.** This variant is specific to Flash-Next:
  - l2 normalization of the heads `x/√(Σx²+ε)`, instead of the RMS unit of
    the other families, which computes `x/√(Σx²+d·ε)`;
  - gate `σ(z)` or `SiLU(z)` depending on `output_gate_type`;
  - `linear_attn.norm` with a direct `w` gain.
- **QSA.**
  - Indexer: queries normed by `q_layernorm` then rotated by RoPE; raw keys
    averaged over blocks of `compress` tokens, then normed by `k_layernorm`,
    then rotated by RoPE at the first token of the block.
  - Score `Σ_heads ReLU(q·k)/√d`, top-`budget/compress` blocks, plus the tail:
    `compress·min(⌊V/compress⌋, budget/compress) + V mod compress` tokens.
  - GQA attention with a `q_proj` interleaved per head (query | gate), and
    `σ(gate)` applied before `o_proj`.
  - mRoPE over 64 dimensions, θ = 1e7, with the same positions on the three
    axes for text only.
- **PLE.**
  - n-gram hash: XOR of the `token × multiplier` products in u64, modulo one
    prime per head, plus the head offset; EOS at segment boundaries.
  - E4M3 gather multiplied by the per-tensor scale.
  - Gate `σ(sign(s)·√max(|s|, 1e-6))`.
  - Depthwise convolution with kernel 4 and dilation 3.
  - The result is added to the streams before the attention hyper-connection
    of the layer at index 1.
- **MoE.** f32 softmax over all experts, top-k, renormalization, then shared
  expert multiplied by `σ(gate)`. Experts are dequantized one at a time and
  only if routed.
- **Loader.**
  - Config: invariants checked in order, dimensions bounded to 2^20,
    arithmetic checked, zero `group_size` rejected.
  - Exact inventory of the tensors of the trunk **and of the MTP sidecar**:
    shapes, dtypes, affine triplets and their bits, physical ranges.
  - n-gram table, with hash buffers recomputed by SplitMix64 (seed 1234).
  - Bounded reads and on-demand dequantization.

## Oracles and near-ties

Tolerances:

- per layer: relative norm `‖a−b‖/‖b‖` ≤ 1e-4, measured on the torch input of
  the previous layer (local ablation);
- logits: KL(oracle‖rust) ≤ 1e-3, both on average and at the per-token
  maximum;
- identical top-1.

The goldens freeze the **oracle scores**: router logits and indexer scores
for each query.

A near-tie is accepted only if the oracle justifies it:

- **Swapped expert**: its torch probability must be at the torch top-k
  threshold, within 1e-5. The swaps are logged.
- **Swapped QSA block**: same rule, with the torch scores. In addition, the
  Rust indexer scores must equal those of torch within 1e-4, on all queries.

A negative test checks that an indexer whose Rust scores are all zero is
indeed rejected.

Two passes are measured:

- **Ablation**: the torch selection is imposed on every QSA layer. This is
  the one that gates the outputs.
- **Native chained pass**: the indexer's own selection, on the chained Rust
  input. It is measured, with a wide guard of 1e-2 in relative norm.

### N1: synthetic model, in the repository, no weights

The fixture `tests/fixtures/qwen4exp_mini` is 825 490 bytes. It contains a
3-layer model (DeltaNet, DeltaNet + PLE, QSA), with hidden 64, hc 2, 4 experts
top-2, a 4-head unaligned indexer and a QSA budget of 16 tokens in blocks of
4. The sequence is 40 tokens, with an EOS at position 17.

All weights are random but exactly representable in q4e8: the conversion is
lossless. The test chains conversion, loader and forward, then compares with
the official outputs. The output of the last layer is captured by a hook.

| measure | value |
|---|---|
| layers 0 to 2 (local / imposed chained / native chained) | ≤ 4.4e-7 / ≤ 2.8e-7 / ≤ 2.8e-7 |
| final mixer | 2.1e-7 |
| logits | mean KL 2.6e-15, max 1.2e-14, identical top-1; same in native pass |
| routing | identical; minimum margin of the oracle at the threshold: 4.2e-3 |
| QSA (random indexer) | Rust scores equal to torch scores; 0 ties |
| QSA golden with a clear margin (margin 2.8e-2) | identical selection with no near-tie, output 2.4e-7 |

Regeneration: `tools/flashnext/make_mini_fixture.py`, seed 20261110,
torch 2.14.1 and transformers 5.20.2 (see `tools/flashnext/README.md` and
`RECIPE.json`). The sha256 values are frozen in the test, and the fixture is
under the repository license.

### N2: real q4e8 v2 weights

These tests are ignored by default. They are enabled with
`SARAGOSSA_QWEN4EXP_DIR` and `SARAGOSSA_QWEN4EXP_GOLDEN`.

The goldens come from `tools/flashnext/oracle_dump.py`: official
`Qwen4ExpTextDecoderLayer` layers, with experts placed in the official module.
Before inference, the tests check `provenance.json`, which contains one entry
per golden:

- the fingerprint of the golden;
- the fingerprints of `config.json` and of each weight file actually opened
  (shards, MTP, `ngram/meta.json` and the table it points to), **recomputed
  on disk**;
- the transformers version, the sdpa backend and the f32 dtype.

`oracle_dump.py` refuses to mix, in the same folder, goldens coming from other
weights, another config or another environment. The refusal happens before
any write, and publication is atomic. A Rust test modifies in turn a shard,
the table, the config and the golden, then redirects `meta.json` to another
table, and requires a refusal.

For layers 0 to 3, a single sequence of 8000 tokens is enough: since
everything is causal, its prefixes give the lengths 64, 2047 to 2052 and 3000.
The local gate is checked on each of these prefixes.

| layer | local (all prefixes, excluding justified swaps) | native chained (8000) | native swaps and gaps |
|---|---|---|---|
| 0 (DeltaNet) | ≤ 1.7e-6 | 1.6e-6 | none |
| 1 (DeltaNet + PLE) | ≤ 7.6e-7 | 2.1e-6 | none |
| 2 (DeltaNet) | ≤ 7.1e-7 | 1.1e-4 | native pass: 1 routing flipped |
| 3 (QSA) | ≤ 5.0e-7 | 1.6e-4 | token 159: experts 79 ↔ 373, justified by the oracle; native pass: 2 routings and 36 QSA selections ≠ torch |

QSA boundaries: from V = 2047 to 2051, the selection is dense and identical to
torch. At V = 2052, the actual selection keeps 2048 tokens, identical to
torch. On the real weights, the Rust indexer scores equal those of torch, with
no ties at all.

In the native pass, the input drift flips a few routings and selections,
hence a relative error of 1e-4 when chaining layers. With the selection
imposed, the local error of layer 3 stays at 4.2e-7, excluding token 159.

Full model (48 layers, mixer, lm_head) on 4 prompts of 14 to 32 tokens: mean
KL at most 6.8e-11, max KL at most 5.3e-10, logits within a relative error of
2.7e-6 to 5.8e-6, identical top-1 everywhere.

## Measured cost (M5 Max, CPU, test binary alone)

| pass | duration | peak (`peak memory footprint`) |
|---|---|---|
| full model, 4 short prompts | 286 s | 0.96 GB |
| layers 0 to 3 over 8000 tokens, test included | 394 s | 5.1 GB |

The second peak includes the loaded goldens and several `[8000, 10240]` f32
residuals (328 MB each) kept by the test. It therefore does not measure the
reference in isolation. The reference keeps the weights bounded to one layer
at a time, but its activations grow with the sequence length.
