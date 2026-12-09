# Image to LLM qualification: stage 3

Base: `2752d0f`, branch `feat/vision-mrope`. Python embeddings are provided,
with no Rust ViT. Media transports remain rejected.

The Transformers 5.8.1 / torch 2.12.0 calibration of the dense BF16 Qwen was
frozen in `12f9626` before the first comparison of the Rust logits. It covers
six prompts, three of them multi-image, then 16 forced tokens: 17 states ×
248 320 logits per prompt. Each RMS, max-abs and maximum probability error
threshold is exactly twice the observed BF16 noise.
SHA256 of the manifest:
`aeb004947b672651f35d1510fa2794cd6376e67d54234cf65beddfaebec59b41`.
The 851 LLM tensors, the embeddings and the 146 executed sources are
fingerprinted; the twelve payloads are synthetic logits, not weights.

| Check | Scope | Result |
|---|---|---|
| Insertion and positions | 24 Python prompts, four checkpoints | Exact |
| SSD cache v5 | Delta, resume before/after an image, tampering | 3 tests passed |
| RAM cache | Content, parameters and media boundaries | Hit/miss as expected |
| Real Qwen3.6 A/B | One and several images, 16 tokens AR/MTP/DFlash | Identical, acceptance and rollback covered |
| Qwen3.8 u4ls text | Strict oracle, 96 states | 0 disagreements, 0 overruns |
| Qwen3.6 BF16 text | Historical oracle, 96 states | Passed, 2 disagreements allowed by its existing gate |
| Vision logits f32 | Per-op, full and split resident | 306/306 states, three gates met |

The worst error/threshold ratios are **0.242916** (RMS), **0.245259**
(max-abs) and **0.922630** (probability), all below 1. The observed maxima
are 0.021756, 0.165569 and 0.011912 respectively; each state is compared to
its own thresholds, with no recalibration.

`cargo fmt --all -- --check`, Clippy on all targets/features with
`-D warnings`, `cargo build` and `cargo test --release --all-features`
finish with exit code 0: **1 301 tests passed, 268 ignored**. The three
ignored GPU oracles are run explicitly and pass; the six Python fixture tests
pass too. GPU runs use the project lock, priority 5, with tickets under 30
minutes.

Vision prefill keeps Q/K/V in f32 and uses the sequential linear recurrence.
The NAX text paths are unchanged. M-RoPE applies only to full-attention
layers; KV addresses follow the tokens and the RoPE position follows
`tokens + rope_delta`.

The Qwen3.6 **f32 text oracle stays red on both the base and the candidate**:
1 greedy disagreement and 1 metric overrun out of 96 states, maximum KL
0.026721 for a gate at 0.02. The 96 tokens and the printed metrics are
identical between the two binaries. Neither this capture nor its gate is
modified. For Qwen3.8, the u4ls weights and the local tokenizer matching the
expected SHA were brought together with temporary read-only links; another
local 4-bit copy holds different weights.

The A/B qualifies the ordinary draft/verifiers of the internal entry. The
GPU-controlled MTP prototype, the vision batches and the media transports
remain outside the qualification. Performance and peak memory are not
measured in this stage. No download and no write into the weight folders.
