# Flash-Next FAST prefill casts

The warm M5 Max dispatch traces for Qwen4-35B-A3B contain 582 standalone
`f32_to_bf16` calls at 4k and 4,796 at 32k. With
[`SARAGOSSA_QWEN4_PREFILL_NO_CAST=1`](../design/configuration.md#flash-next-prefill-casts),
eligible sites account for 91.66% and 93.33% of that baseline cast time.
These percentages measure coverage. Measuring the change in time to first
token requires a separate run with profiling off.

## Counting the calls

Group the `GPU dispatch` events named `f32_to_bf16` by section and adjacent
kernels, in dispatch order. Sum `dur` in microseconds before rounding.
For the consecutive casts before the router GEMM, the encoder converts
the token rows first and the router weights second. The sparse attention
mirror similarly extends keys before values.

Each 2,048-row chunk traverses 30 DeltaNet and 10 QSA layers. Each layer
has two HC casts, two attention casts and three MoE casts. PLE runs once
per chunk. Starting with chunk two, sparse QSA adds two casts per QSA
layer. The first sparse extension includes the dense prefix. For `C`
chunks this gives `281 × C + 20 × (C − 1)` calls.

| Consumer | Calls per applicable layer per chunk | 4k calls | 4k ms | 32k calls | 32k ms | Action under the switch |
|---|---:|---:|---:|---:|---:|---|
| Shared expert down | 1 | 80 | 44.877 | 640 | 316.134 | SwiGLU writes bf16 |
| Router weight | 1 | 80 | 15.361 | 640 | 234.270 | Round once at load |
| DeltaNet QKV and Z | 1 | 60 | 19.249 | 480 | 173.282 | Read the attention HC copy |
| DeltaNet output | 1 | 60 | 10.832 | 480 | 95.267 | Sigmoid RMS gate writes bf16 |
| Router input, routed and shared gate/up | 1 | 80 | 7.385 | 640 | 68.503 | Share the MLP HC copy |
| HC up/mix | 2 | 160 | 1.973 | 1,280 | 17.882 | Both low-rank SiLUs write bf16 |
| QSA Q/gate, K, V and index QK | 1 | 20 | 1.844 | 160 | 16.969 | Share the attention HC copy |
| QSA output | 1 | 20 | 3.541 | 160 | 35.184 | Keep gate conversion |
| Sparse QSA keys | 1 | 10 | 3.747 | 150 | 8.962 | Keep mirror extension |
| Sparse QSA values | 1 | 10 | 0.453 | 150 | 7.553 | Keep mirror extension |
| PLE key and value | 1 per chunk | 2 | 1.495 | 16 | 14.262 | Keep one shared conversion |
| **Targeted** | | **540** | **101.521** | **4,320** | **922.307** | |
| **Total** | | **582** | **110.757** | **4,796** | **988.268** | |

## Rounding and lifetime

- `LinearNaxInput::bf16_input` lazily converts once per prepared input.
  The HC norm already supplies down and injection with one mirror. After
  their read barrier, fused up/mix can overwrite its prefix with the
  branch rows. The f32 result still feeds the scalar shared gate, DeltaNet
  B+A and any f32 fallback. The next HC combine ends the copy's lifetime.
- Shared expert down and DeltaNet output each have one reader. Select the
  original tiled GEMM before packing its input into the f32 scratch slot.
  The producer finishes the same f32 expression and applies Metal
  `bfloat(value)` once. The GEMM's reduction order stays unchanged.
  The segmented routed expert already produces a bf16 intermediate.
- The dense router is immutable. It retains the f32 weights for decode
  and uses a round-to-nearest-even upload for its FAST copy. A non-finite
  or subnormal input leaves the original conversion in place. The
  256 × 2,048 copy takes 1 MiB per trunk layer. The temporary conversion
  vector and the HC injection upload run sequentially.

Short chunks, unavailable tiles, strict verification and alternative
projection paths retain the corresponding fallback. The HC copy requires
both the norm mirror and fused up/mix. Direct DeltaNet output requires
the ordinary sigmoid gate and the FAST u8 path.

### Other selectors

These alternatives contributed zero additional casts in the two traces.
They explain why counts can differ on another configuration.

| Site | When a standalone cast can appear |
|---|---|
| HC down and injection | Without the norm mirror they share one lazy input conversion per HC site. Separate HC up can still convert the low-rank rows once. |
| DeltaNet | Split QKV and Z can each convert the activation without an HC copy. The optional B+A NAX projection reuses the prepared input and can convert its own dense weight once. |
| MoE | With both segmented and fused routed SwiGLU unavailable, the grouped encoder converts the routed intermediate once before down. The scalar shared gate always reads f32. |
| Resident projections | The shared QSA and PLE groups prepare one copy for compatible gs64 weights. A projection that leaves the group can perform its own conversion in the selected GEMM wrapper. |

## Remaining calls

The QSA gate could round in its epilogue after the output projection has
selected a bf16 reader. A future KV append could emit both planes for new
rows, but restoration and a dense prefix still need backfill. PLE already
shares one conversion across both projections. Rounding during embedding
staging or LUT gather would avoid repeating the same work in two GEMMs.
