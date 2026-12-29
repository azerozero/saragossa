# CPU reference operations and text embeddings

`src/ops/cpu.rs` works on host tensors and slices. The operations have no
device selection, runtime switch or model state. Flash-Next and Olala use
the same bias-free tensor projection, sigmoid, SiLU and grouped RMSNorm.
Flash-Next keeps its partial RoPE. The two references still own their
attention, routing, cache and rounding policies.

| Operation | Rounding and layout |
| --- | --- |
| Sigmoid and SiLU | The CPU routers and DeltaNet use the same f32 sigmoid. Reference SiLU multiplies by the rounded sigmoid. The tensor activation retains its division. |
| RMSNorm | Sum squares in f32 within each row, head or group. A direct gain multiplies the normalized value, a unit head has no gain, and Olala and Flash-Next apply `1 + w` after normalizing the groups. |
| BERT projections and scores | `text_embedder/math.rs` keeps eight f32 accumulators, the original pairwise reduction and a separate tail. Projections add bias after the dot product. |
| BERT LayerNorm and GELU | The embedding and both post-residual norms accumulate mean and variance in f64. Normalized values round to f32 before scale and bias. GELU evaluates the erf approximation in f64. |
| Attention softmax | BERT and [audio](audio-ops.md) share the ordered f32 exponential sum. BERT leaves a row with a non-finite maximum unchanged and divides even when the sum is NaN. Audio divides only for a positive sum. |

BERT attends to every position in both directions. The mask weights only
the final mean. Empty text still goes through the query or passage prefix
and tokenizer. An empty token sequence or a zero mask produces a zero
vector. Mean pooling and L2 normalization each use a floor of `1e-9`.

## Checking identity

The self-contained tests cover cancellation in a 17-element projection,
one and three Rayon workers at lengths 1, 2, 8, 31, 32 and 33, and the
effect of a later masked token on the first row. The one-layer fixture
in `tests/embedder_synthetic.rs` checks all 384 normalized coordinates
against the analytical solution. The Olala and Flash-Next mini models
retain their external oracles. The dependency check in
`test_support/cpu_oracles.rs` scans the shared code as well as its callers.

For local E5 replay, set `SARAGOSSA_EMBEDDER_DIR` to the snapshot in
`tests/fixtures/goldens/embedder/e5.json` and `SARAGOSSA_REQUIRE_REAL_MODELS=1`.
Run the ignored `external_embedder_known_differences_are_stable` test
with `--nocapture` before and after the change on the same host, build
profile and weights. Compare all 20 indexed SHA-256 digests of the
little-endian f32 vectors, cosines and maximum absolute errors.

The Sentence Transformers thresholds remain cosine ≥ 0.9999 and maximum
absolute error ≤ 0.001. The known-difference test requires exactly
`8/query` (empty text). The separate
`external_embedder_strict_parity_matches_sentence_transformers` test
requires no differences and continues to report that case as a failure.
