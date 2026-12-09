# Loading Qwen3.5 HF RMSNorms

Raw Hugging Face Qwen3.5 checkpoints store the decoder RMSNorms with the
convention `rms_norm(x) * (1 + weight)`. The loader used `weight` directly,
which distorted the activations on both CPU and Metal and produced incoherent
text.

`mlx_lm/models/qwen3_5.py`, in `TextModel.sanitize()`, already adds this offset
to the input, post-attention, Q/K and final norms. It detects the raw format
from the `[channels, 1, kernel]` convolutions, which it then transposes to
`[channels, kernel, 1]`. The gated norm `linear_attn.norm.weight` has no offset.
The distinction is also explicit in the Transformers classes
`Qwen3_5RMSNorm` and `Qwen3_5RMSNormGated`.

The loader now applies the offset in f32 after decoding the weights, only for
the families `qwen3_5`, `qwen3_5_text`, `qwen3_5_moe` and `qwen3_5_moe_text`
with an HF convolution in the loaded text trunk. Detection depends on neither
the dtype nor the prefix. MLX exports, including unquantized ones, keep their
already converted norms. Computing in f32 avoids the intermediate BF16 rounding
done by some MLX exports.

The HF prefixes `model.language_model.*` and `lm_head.weight` were already
recognized correctly, as was `model.*` for text checkpoints. The vision/MTP
sections are not loaded into the text decoder. The two conv1d layouts have the
same value order and are already accepted by the kernels. `A_log`, `dt_bias`
and the separate QKV/Z projections are unchanged.

The defect affects in particular Qwen3.8-27B-BF16 and Arete-27B-BF16, both
declared `qwen3_5`, as well as the other HF checkpoints of these families that
use this convention. It is not a general BF16 decoding defect: classic Qwen3
and Llama must not receive this offset. Qwen3-Next also has offset norms in
Transformers, but its HF format needs other conversions (fused projections and
experts) and this fix does not make it compatible.

## Synthetic regression

```sh
cargo test --no-default-features --lib qwen35_sanitize_tests
```

The loading test compares the tensors and the CPU logits of a small HF BF16
checkpoint and of its MLX equivalent, with several prefixes, tied or separate
embeddings, and stray vision/MTP sections. Without the call to the fix, the HF
logits of this fixture cancel out and the test fails. A second test checks the
norm categories, the families and the preservation of MLX weights.

## Check with real weights

Set `MODEL_DIR` to a local HF checkpoint, then run a short greedy generation,
with no warmup or benchmark:

```sh
cargo build --release
SARAGOSSA_RUST_WARMUP=0 SARAGOSSA_RUST_MTP_DECODE=0 target/release/saragossa \
  --model-dir "$MODEL_DIR" --prompt 'The capital of France is' \
  --max-tokens 12 --temperature 0 --backend metal
```

The `cpu` backend goes through the same norm handling; its BF16 matrices are
expanded to f32 and need more memory.

Validation of 14 November 2026 on Qwen3.8-27B-BF16, Metal backend, cap of 12
tokens, temperature zero, warmup and MTP disabled:

```text
The capital of France is **Paris**.
```

The headers and a sample of the Arete-27B-BF16 norms show the same HF
convention; no second real generation was run.
