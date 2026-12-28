# Gemma shared Metal operations

Set these switches before opening a Gemma decoder. Each defaults to **off**
and applies to that decoder's executor. Qwen's switches are independent.

| Switch | What changes when set to `1` |
| --- | --- |
| `SARAGOSSA_OPS_GEMMA_LINEAR` | Standalone, owned and resident projections use the shared selector. Kernel priority, full matrix width, offsets and precision stay specific to each entry. |
| `SARAGOSSA_OPS_GEMMA_NORM` | Row RMS uses the shared reduction plan. Prefill Q/K validate the direct gain and the rotated view. V uses the same gain-free f32 reduction in prefill and decode. |
| `SARAGOSSA_OPS_GEMMA_WINDOW` | Prefill and decode use a checked absolute end position. A window covering the prefix keeps causal dispatch. A shorter window masks each query separately. |

The window includes the current query. At a prefix length of 1024 a
1024-key window is causal. At 1025 the last query starts at key 1, while
the first query still needs key 0. Keep the whole valid prefix in the
contiguous cache. The long causal and windowed fallback kernels are unchanged.

Gemma 4 uses the loaded gain directly. The loader already adds the offset
for Gemma 2/3. Global layers that share K and V copy raw K **before**
rotation, then normalize V without a gain. The per-layer Q scale,
rotary frequencies and final logit softcap stay with the decoder.

## Bit identity

The synthetic Metal tests in `metal_backend::prefill::tests::gemma_ops`
run each switch alone and all three together against the original path.
They need no model or environment settings. The dense test records the
GEGLU down projection. The parallel test also checks the scaled router
scores and IDs, the two normalized branches and their sum before final
normalization. Both check rotated Q/K, V, valid KV, output and dispatches.
The 16-wide heads use a query scalar of 256 to exercise Q scaling.

`decoder::gemma_ops::gemma_decode_witness_synthetic` sets the switches
on its own executor, one at a time and together. It checks which plans
each token visits and compares logits and valid KV bit for bit with all
switches off. The third token in a two-key window must ignore key 0.
`decode_resident::tests::gemma_decode_tails_synthetic` checks the dense
and parallel tails against their arithmetic oracles with shared projections
and RMS enabled. Attention runs before those tails.

The synthetic projection checks exercise dense weights. Only the private
checkpoint replay covers the Gemma quantized projection entries
(`gemma_standalone`, `gemma_owned` and `gemma_resident`). Quantized
MoE expert fixtures use a separate dispatch path.

For an isolated replay, compare the frozen pre-migration witness, the
candidate with switches unset and the candidate with all switches on.
Use a fresh process for each checkpoint, policy and fast-math setting.
`SARAGOSSA_OPS_SHADOW=1` also runs the synthetic comparisons inside
a process with an explicit witness profile.

The ignored `decoder::gemma_ops::gemma_replay_real` test needs Metal,
`devtools` and a local Gemma 4 26B-A4B checkpoint. It reads
`SARAGOSSA_GEMMA4_DIR`, `OPS8_LENGTH` (1024, 2048 or 4100) and
`OPS8_PREFILL` (`resident` or `per_op`). The lengths include the chat
envelope. The same fixture supplies three forced tokens. Compare the
last normalized hidden row, raw and capped logits, greedy choices,
valid KV for every layer, router selections and the next token.
At 4100 the resident path must issue five global d512 long dispatches.
The per-op path must issue none.

The resident limit remains 4100 by default. A positive
`SARAGOSSA_RUST_PREFILL_RESIDENT_GEMMA4_MAX_TOKENS` overrides it.
At the limit plus one, resident prefill declines before embedding by
returning `Ok(None)`. Ordinary dispatch then falls back to per-op prefill,
as on `main`. An execution error after admission still propagates.

## Independent quality gate

The [existing Gemma 4 measurements](gemma4-prefill.md) report **126/128**
top-1 agreements at 4100 on **both** paths. The MLX bf16 reference
requires **127/128**. This pre-existing failure remains a separate
quality result even when every bit matches the frozen engine.

Keep the MLX f32 top-64 partition and remaining mass, the original
128 forced positions and the length-specific bf16 noise. Mean KL and
p99 probability error must each stay within 1.5 times that noise.
The top-1 threshold is unchanged. The shorter references passed in
the original campaign. New measurements are required for these opt-ins.
