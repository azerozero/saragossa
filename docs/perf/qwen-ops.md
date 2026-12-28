# Qwen dense and MoE on Metal

These opt-ins apply to the Qwen decoder's own executor. All default to
off. Set them before opening the model. Compare a fresh process for
each profile, math mode and checkpoint.

| Switch | Scope |
| --- | --- |
| `SARAGOSSA_OPS_QWEN_LINEAR` | Standalone, owned and resident projections. The selector keeps each entry's original priority and selects a suffix at full width. Adjacent products may share an already required bf16 input. |
| `SARAGOSSA_OPS_QWEN_NORM` | Row RMS, both SIMD reductions and residual addition with two outputs. The loader owns gain preparation. |
| `SARAGOSSA_OPS_QWEN_SCAN` | RMS/SiLU DeltaNet, including captured rows, inverse factors and in-place state. |
| `SARAGOSSA_OPS_QWEN_MOE` | Owned, resident, cooperative prefill and verification plans. The residual and router order stay with the caller. |
| `SARAGOSSA_OPS_QWEN_ENCODE_AHEAD` | Greedy pipelined generation on a fully resident shared-expert Qwen MoE. One command runs while the next is recorded. |

Encode-ahead requires at least three requested tokens. Sampling, callback
draining, stop sequences, constraints, concurrent encoders, per-section
counters and decode profiling keep their existing drivers. There are two
scratch slots. Only a completed command advances the published cache.
Stopping discards the next recording, including any error from building
it. Every submission still passes admission, completion and duty checks.
The ordinary pipeline may submit several steps before reading a stop token.
Consequently the count of executed steps can decrease on early stop.

## Why three-dispatch decode stops here

The current specialization in `ops/moe/decode.rs` requires 256 experts,
top eight, widths 2048 and 512, routed u4 group 64, shared gate/up/down
u8 group 128, and a dense f32 router and shared scalar gate. The shader
reads the scalar gate as floats. The Qwen loader preserves its affine
representation. Even a Qwen3.6 oQ4 layout with u8 group 128 shared
projections can carry a u8 group 64 scalar gate.

The single-row specialization starts at zero and assumes the Flash-Next
wide router, parallel top-k and fused combine. Supplying a residual selects
**two** verification rows. Qwen's resident step has one row and a residual.
Reinterpreting that row, dequantizing the gate, or moving the residual
outside the sum would change the contract. No Qwen switch selects that
fusion. A separate specialization would need a one-row residual, the
checkpoint's actual gate formats and a witness for its reduction order.

## Qualification

The ignored projection and state tests in `metal_backend::tests::qwen_ops`
compare raw words and selected paths. Use `SARAGOSSA_OPS_SHADOW=1` for the
independent fixed-depth MTP replay. The real-model tests require Metal,
the `devtools` feature and a local model. Compare logits, valid KV,
convolution, SSM, routed IDs and scores, rollback, continuation and MTP
outputs at identical call boundaries. A declined path or a missing witness
leaves that case unverified. No speedup or default promotion is implied.
