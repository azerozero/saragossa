# MLX weights with micro-scales

Dense projections and embeddings accept the MLX modes `mxfp4`, `nvfp4` and
`mxfp8`. Codes stay packed in U32 and scales in U8, with no affine bias. An
`UnsupportedQuantization` error reports an unknown mode; an incompatible
group, dtype or shape is rejected before the weights are loaded.

| JSON mode | Weight code | Scale | Group | Bits |
|---|---|---|---:|---:|
| `mxfp4` | E2M1 | E8M0 | 32 | 4 |
| `nvfp4` | E2M1 | E4M3 | 16 | 4 |
| `mxfp8` | E4M3 | E8M0 | 32 | 8 |

The MLX configuration uses `quantization.mode`, `group_size` and `bits`.
Per-layer-path parameters take priority over the shared ones. The `affine`
mode, and legacy configurations without `mode`, keep their usual
representation.

Columns are contiguous: eight FP4 nibbles or four FP8 bytes per word, least
significant code first. Scales follow the column groups of each row.
`MicroQuantizedTensor` provides f32 dequantization, single-row reads and the
reference CPU product. This storage never goes through the affine kernels.

The contract follows the MLX 0.31.2 headers (`fp4.h`, `fp8.h`,
`fp_quantized.h`) and the mlx-lm 0.31.3 converter. In particular, the local
header decodes E4M3 `0x7f` as 480 and E8M0 `0xff` as +inf. The NVFP4 format
of this converter has no extra global factor. GGUF representations and
layers that also quantize their activations are not aliases of this format.

On Metal, QMV keeps the compact codes. From 16 rows, with K divisible by
64, the NAX GEMM loads the weights into a 64×64 bf16 tile and accumulates in
f32; activations are rounded to bf16. Other sizes use the per-row QMV. GPU
tests are ignored by default and must run under the machine's GPU lock. The
current micro backend requires the NAX primitives of the Metal compiler.
Rank-3 expert stacks are rejected; this implementation covers rank-2
projections and embeddings.

## Local verification

The CPU tests cover the decoding tables, packing, groups, rows and loading
from separate shards. The Metal tests `micro_dequant_and_matmul_bit_exact`
and `micro_all_scale_bytes_bit_exact` compare bits exactly on hand-built
vectors. The ignored test `micro_bandwidth_and_gemm_probe` prints the weight
and scale bytes read per second, plus the TFLOPS and the u4 comparison.
Timings include commit/wait, amortized over several dispatches.

The `quant_micro` example measures the existing KL corpus without changing
its goldens:

```sh
cargo build --release --example quant_micro
# Run each of the following commands under the machine's GPU lock.
target/release/examples/quant_micro capture "$BF16_MODEL" "$LOCAL_REFERENCE"
target/release/examples/quant_micro score "$QUANTIZED_MODEL" "$LOCAL_REFERENCE"
target/release/examples/quant_micro bench "$QUANTIZED_MODEL" "$LOCAL_BENCH"
```

The capture is a separate local artifact: top-64 and remaining mass over
eight chunks of 512 tokens, with the last 256 positions scored. The
candidate must keep the vocabulary and the corpus tokens of the reference.
The output reports mean KL, p99/max Δp and top-1 agreement; no threshold of
the existing oracles is changed. The benchmark runs one warm-up and three
measurements, for prompts of 1,024 and 4,096 tokens and 64 generated
tokens, keeping the IDs to compare backends.
