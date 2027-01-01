# Shared operations and fallbacks

Set the switches before opening a model. Use `1` to enable a path and
`0` to restore its control. Start a fresh process for each comparison.
[Runtime flags](../../src/runtime_flags.rs) resolve Qwen and Gemma settings
for the decoder's executor. Olala, Flash-Next and the three audio settings
are cached per process. The arena has its own cache.

The tables distinguish the control selected by `0` from a kernel declining
a particular shape. A checked plan can reject an invalid view with an error.
Only a decline before writing allows a retry. The model still owns weights,
cache positions, command submission and sampling.

## Qwen dense and MoE

All five switches default **off**. They apply to the [Qwen decoder](qwen-ops.md).
Flash-Next uses [separate switches](#flash-next).

| Switch | Default | Selected path with `1` | Control and fallback |
| --- | --- | --- | --- |
| `SARAGOSSA_OPS_QWEN_LINEAR` | Off | `projection::Entry` for standalone, owned and resident products. Unfused dense prefill can share an existing bf16 conversion for compatible gate/up products. | Original per-entry selectors. An ineligible pair runs two products. See [projection choices](#projection-choices). |
| `SARAGOSSA_OPS_QWEN_NORM` | Off | `Rms::Rows`, `Simd` (ordinary or u3) or `Add` checks spans and binds the matching row kernel. | Direct bindings to the same RMS kernels. The residual sum and normalized output remain separate. |
| `SARAGOSSA_OPS_QWEN_SCAN` | Off | `Delta::Sequence`, `Row` or `Inverse` checks the RMS/SiLU DeltaNet buffers, state and journal offsets, including captured rows. | Direct sequence, row or inverse bindings. L2/sigmoid bypasses this plan. No Flash-Next pipeline is enabled. |
| `SARAGOSSA_OPS_QWEN_MOE` | Off | `moe::qwen::Plan` checks slots and selects gather, overlapping decode, cooperative prefill or multi-row verification at the caller's level. | Local phase and slot checks. Owned, non-overlapping, non-cooperative and level-zero or singleton verification paths use gather. No Flash-Next three-dispatch fusion. |
| `SARAGOSSA_OPS_QWEN_ENCODE_AHEAD` | Off | Two scratch slots let greedy shared-expert MoE decode record the next command while one executes. Only completion publishes cache progress. | Ordinary generation driver for fewer than three requested tokens, nonresident layers, sampling, constraints, stop sequences, callback draining, concurrent encoding or profiling. An early stop discards the next recording. |

## Gemma

All three switches default **off**. Both the dense GEGLU and parallel MoE
branches keep their own scales, sums and final softcap. See the
[Gemma replay and long-context checks](gemma-ops.md).

| Switch | Default | Selected path with `1` | Control and fallback |
| --- | --- | --- | --- |
| `SARAGOSSA_OPS_GEMMA_LINEAR` | Off | The three [projection entries](#projection-choices) on Gemma's executor. | Original standalone, owned and resident selectors. No Qwen gate/up pairing. |
| `SARAGOSSA_OPS_GEMMA_NORM` | Off | Shared `Rms` and `Heads` plans. Prefill Q/K validate the prepared gain and rotated view. V uses `rms_norm_heads_no_scale_f32` in prefill and decode. | Direct RMS, rotary and gain-free V bindings. Shared K/V layers copy raw K before rotation. The loader already adjusts Gemma 2/3 gains. |
| `SARAGOSSA_OPS_GEMMA_WINDOW` | Off | `CausalWindow` checks the absolute end. A covering window uses causal attention. A shorter one selects per-query windowed prefill and a shifted decode start. | Local mask and start calculation with the same causal, sliding and long kernels. Keep the full valid prefix for earlier queries. |

Gemma 4 resident prefill normally admits up to 4,100 tokens. Above the
configured limit it declines before embedding and per-op prefill takes over.
A failure after admission propagates. The existing [quality result](gemma4-prefill.md)
at 4,100 is 126/128 top-1 agreements on both paths against a 127/128 target.

### Projection choices

[Entry selection](../../src/metal_backend/ops/linear/projection.rs) preserves
the [affine priority](../../src/metal_backend/matmul_select.rs) of each caller.
The RMS plans likewise keep `rms_norm_rows_f32`, `rms_norm_simd_rows_f32`,
`rms_norm_simd_u3_rows_f32` and `add_rms_norm_rows_f32` distinct.

| Entry or storage | Eligible path | Fallback |
| --- | --- | --- |
| Standalone affine | QMM2 first for eligible pairs, then width-specific u2/3/4/5/6/8 QMV, including the fast batched u6 option. | Generic `affine_matmul_rhs_t_u32_f32`. No QMV-T, skinny, QMM8 or NAX. |
| Owned affine | Eligible exact-weight NA, QMM2, QMV-T, skinny, QMM8, then width-specific tiled NA and QMV choices. Only owned weights have identity-based u4 floor exceptions and the dequantized GEMM option. | Width-specific QMV or generic affine. An unsupported byte alignment selects generic affine. |
| Resident affine | Same priority without owned-only exceptions. A suffix selects as one row at the original output width, then binds the shifted views. | Aligned QMV variants where eligible, otherwise generic affine with the original byte offsets. |
| Dense f32 | Standalone tiled GEMM when requested for multiple rows. Owned and resident entries can select fast QMV. | Scalar dense QMV. |
| Dense bf16 | Preserve the existing x1 or split x2 GEMM policy and pipeline checks. Only products already using x1 can share its rounded input. | Row, staged or scalar bf16 QMV according to shape. |
| MXFP4, NVFP4, MXFP8 | Micro GEMM for at least 16 rows and K divisible by 64. | Micro QMV. |

Olala and Flash-Next also use the [resident NAX selector](../../src/metal_backend/matmul_linear.rs).
It requires at least 32 rows, K divisible by 64, valid spans and a matching
pipeline. Precise splits the f32 activation against bf16 weights. Fast
can round dense operands to bf16 or take an eligible tiled u8 path.
If the selector declines, each family keeps its own fallback below.

## Whisper and Qwen3-TTS

The first audio operation resolves all three switches together. Each
defaults **off**. See [audio replays](audio-ops.md) for the precision,
streaming and checkpoint cases.

| Switch | Default | Selected path with `1` | Control and fallback |
| --- | --- | --- | --- |
| `SARAGOSSA_OPS_WHISPER_LINEAR` | Off | `DenseKernel::GemmNa` for prepared bf16 encoder and cross-attention KV products, otherwise f32 `Gemm`. Decode uses `QmvBf16` only with an enabled policy and row-major bf16 weights. | Original GEMM and QMV bindings. Missing bf16 row weights use f32 `Qmv`. Missing weights after NA preparation are an error. Diarization keeps its own encoder policy. |
| `SARAGOSSA_OPS_TTS_PREDICTOR` | Off | Predictor-only `PredictorInput`, `PredictorLayer` and single-row output and codebook projections. Eligible u6 QKV uses one concatenated weight, a merged three-weight dispatch or three offset writes. | Original predictor bindings. A declined bias fusion adds bias once after the product. A rejected fused layer returns to the general decoder before KV append. The talker and draw order stay unchanged. |
| `SARAGOSSA_OPS_AUDIO_CPU` | Off | `AudioMath` selects shared dot products, erf GELU and ordered softmax before Rayon for codec and Mimi, including nearest-code search. The speaker encoder shares softmax. | Frozen scalar functions in [audio_math.rs](../../src/tts/audio_math.rs). Sampling softmax is independent. |

Whisper's decoder FFN permits bf16 by default. Attention needs
`SARAGOSSA_STT_DEC_ATTN_BF16=1` as well. Disabling
`SARAGOSSA_STT_DECODE_BF16_QMV` forces f32 QMV. Setting
`SARAGOSSA_STT_F32` also disables encoder bf16 GEMM.

## CPU references and embeddings

[CPU math and BERT](cpu-ops.md) have no migration switch or device fallback.
Olala and Flash-Next use host tensor projection, sigmoid, SiLU and grouped
`1 + w` RMS. Row and head RMS preserve direct and gain-free variants.
BERT keeps its eight-accumulator dot product, f64 LayerNorm statistics and
erf, and its own non-finite softmax policy. The audio switch does not
change embeddings.

## Olala and the resident arena

The eight [Olala switches](olala-ops.md) default **on** even when the
arithmetic profile changes. Arena grouping defaults **off** for all
resident families. Grouping changes how the libraries are built and
preserves the fast-math option of each source.

| Switch | Default | Selected path with `1` | Control and fallback |
| --- | --- | --- | --- |
| `SARAGOSSA_OPS_ARENA_COMPILE` | Off | Build 23 pipelines in three libraries for attention, gates and RoPE/copy. | The original 20 compilation requests for the same pipelines. |
| `SARAGOSSA_OPS_EXPERT_COMPILE` | On | One precise library for eight packed u4/u8 expert entries. | Two libraries of four entries, one per width. Unpacked weights bypass both. |
| `SARAGOSSA_OPS_LINEAR` | On | `ProjectionRows` checks active rows and capacity for V, Mamba and MoE. Try the requested NAX precision on eligible multi-row inputs. | Local projection selector. Singletons and declined products retain decode-order bf16 QMV, continuous f32 accumulation when required, or the resident weight selector. |
| `SARAGOSSA_OPS_NORM` | On | `ProjectionNorm::Query` applies the logarithmic position scale before bf16 rounding. `Factors` keeps B/C in f32. | Local Q and B/C bindings with the same gains, offsets and rounding points. |
| `SARAGOSSA_OPS_KV_RING` | On | `ShiftedKv` checks shifted V-attention KV writes and ring geometry. | Local ring bindings. The model retains the raw last K/V for the next chunk, including wraparound. |
| `SARAGOSSA_OPS_SCAN` | On | `MimoScan` and `StatefulScan` bind in-place Mamba state, chunk bounds and alternating history slots. | Local slot and buffer calculation with the same selected scan kernel. |
| `SARAGOSSA_OPS_MOE_PLAN` | On | `ExpertShape::select` chooses grouped NAX for eligible batched bf16 products, then grouped SIMD or direct when SIMD is enabled. | Local `expert_dispatch` applies the same priority. Without SIMD or NAX, reorganization selects parts for one row or grouped sequential for batches. Sparse bf16 batches below eight slots per expert and paths without reorganization use direct products. |
| `SARAGOSSA_OPS_MOE_PRODUCTS` | On | `ExpertShape::product` binds routed input and output products with IDs or grouped slots and optional affine views. | Local product dimensions and bindings for the same ReLU² kernels. |
| `SARAGOSSA_OPS_MOE_COMBINE` | On | `Combination::Folded` weights the direct output in the product. `Ordered` sums slots in router order after scatter. | Local folded or ordered combination, with the original bias and sum order. |

[Olala arithmetic](../../src/runtime_flags/olala.rs) is independent.
Unpacked bf16 defaults to Xp with precise tiled projections, attention
and grouped experts, the tiled scan and eligible single-token MoE and
Mamba fusions. Build failures for inherited tiled attention, scan,
MoE decode or Mamba decode warn once and fall back to online attention,
the E scan, staged MoE or staged Mamba respectively. An explicit request
for the failed kernel returns the error.

Packed u4/u8 defaults to `weights,reorg`.
Requesting `linear` there uses Fast because Precise needs bf16 weights.
A positive `SARAGOSSA_OLALA_FAST` list replaces the defaults.
`SARAGOSSA_OLALA_EXACT=1` overrides the list with the f32 reference
kernels. Fix cache mode and packing separately. The [v4 quality
checks](olala-v4.md) remain independent of migration identity.

## Flash-Next

Both [row-prefill switches](flashnext-row-prefill-na-exact.md#shared-metal-operations-in-row-prefill)
default **off**. They cover trunk batches of at least two rows, including
MTP prefill and DFlash taps. Single-token decode, MTP history writes,
verification and rollback retain their own paths.

| Switch | Default | Selected path with `1` | Control and fallback |
| --- | --- | --- | --- |
| `SARAGOSSA_QWEN4_OPS_LINEAR` | Off | `ProjectionRows::prefill` plans HC, QSA, DeltaNet and batched FAST PLE products. Eligible groups share a prepared input. | Original per-site bindings. Declined products retain HC split-K or injection, or the resident projection selector. The final HC mixer stays local. |
| `SARAGOSSA_QWEN4_OPS_SCAN` | Off | `DeltaScan` binds the fused f32 L2/sigmoid sequence without rollback captures. Try the pipelined kernel under the existing policy. | Direct sequence bindings. A pipeline decline uses the original dk128 sequence kernel. Captures and non-fused scans stay with the row driver. |

Shipping FAST prefill starts at 2,048 rows. The [acceleration defaults](../acceleration-defaults.md#flash-next-controls)
apply alongside the two adapters, except that `SARAGOSSA_QWEN4_OPS_LINEAR=1`
keeps HC up and mix separate. The first six rows below form the historical
F comparison.

| Default control | Eligible path | Disabled or ineligible path |
| --- | --- | --- |
| `SARAGOSSA_QWEN4_QSA_ONEPASS` | FAST one-pass sparse QSA | Indexed split-K |
| `SARAGOSSA_QWEN4_PREFILL_DN_PIPELINED` | FAST pipelined DeltaNet | Ordinary sequence scan |
| `SARAGOSSA_QWEN4_PREFILL_MOE_SEG` | FAST compact BM32 experts with fused shared combine | Grouped cooperative MoE, then rows if cooperation is unavailable |
| `SARAGOSSA_QWEN4_QSA_INDEXED_AR` | Indexed sparse KV reads in decode and verification | Gather per query |
| `SARAGOSSA_RUST_MOE_SHARED_U8` | Fused shared u8 gate/up and SwiGLU, including eligible verification pairs | Original shared projections |
| `SARAGOSSA_QWEN4_HC_BOUNDARY` | Two-dispatch HC boundaries | Original HC stages |
| `SARAGOSSA_QWEN4_MOE_DECODE` | Three-dispatch eligible AR, depth-one draft and two-row verification | Original seven launches |
| `SARAGOSSA_QWEN4_ENCODE_AHEAD` | Record one eligible AR step or depth-one cycle ahead | Serial recording |
| `SARAGOSSA_QWEN4_HC_UP_MIX` | Fused HC up and stream mix in eligible FAST prefill | Separate projection and mix |
| `SARAGOSSA_QWEN4_PREFILL_DN_U8_GEMM` | [Packed `2x2` DeltaNet projections](flashnext-deltanet-prefill.md#packed-u8-projections) in eligible FAST prefill with native NAX | Original projection selector |

For one-pass QSA, pipelined DeltaNet, packed DeltaNet u8 GEMM, HC boundaries
and three-dispatch MoE, a build failure warns once and disables the
inherited default. An explicit request makes the build error fatal.

`SARAGOSSA_QWEN4_PREFILL_FAST=0` starts at 1,024 rows and leaves decode
accelerations eligible. For replay use `--profile exact` without overrides.
It also disables dense Steel and NA. A row-exact `LinearPolicy::Exact`
can still admit exact-weight NA outside that preset. Strict verification
vetoes even that variant.

## Shadow comparisons

| Switch | Default | Selected path with `1` | Control and fallback |
| --- | --- | --- | --- |
| `SARAGOSSA_OPS_SHADOW` | Off | Test-only comparison against an independent control session, with route checks and ordered captures. | Off by default. Run the selected replay alone unless the synthetic test already compares both arms. Serving builds never replay a live cache or sampler. |

Olala's isolated replay requires `OLALA_EXPECT_OPS` and checks twelve pairs.
Qwen's fixed-depth MTP shadow requires both linear and norm. Gemma prefill
and audio synthetic tests already compare both paths unless a runner
isolates the arms. Flash-Next's dedicated shadow tests select their own
control and candidate independently of this flag.

Compare a frozen witness, current defaults and explicit overrides with
the same device, weights, forced inputs, seed, math mode and call boundaries.
Check the actual dispatch before comparing bits of outputs, routes, valid
state and continuation. A silent fallback leaves the requested kernel
unverified. The [CPU dependency checks](../../src/test_support/ops_dependencies.rs)
scan production imports and independent oracle calculations alongside the
[model reference checks](../../src/test_support/cpu_oracles.rs). Replay
drivers may call both arms. Expected values come from separate arithmetic
or frozen data.
