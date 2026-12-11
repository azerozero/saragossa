# Qwen4-35B Flash-Next: exact NA GEMM by default in the row prefill

The row prefill of the Flash-Next trunk (`prefill_with_rows`, chunks of
`SARAGOSSA_QWEN4_PREFILL_ROWS` rows) runs in the row-exact matmul scope. Until
this change every quantized projection there went through the one-row qmv
kernels, so a chunk gave the bits of the token-by-token replay. The exact-weight
NA GEMM variant `b` (#448: integer codes through the MMA, two f16 activation
pieces with a power-of-two row prescale, affine factor per group in f32) is now
the default inside that scope, from 32 rows and when the NA library is
available (`metal_tensor`).

## Switches

| `SARAGOSSA_RUST_NA_EXACT` | row prefill | other paths |
|---|---|---|
| unset | `b` | off |
| `off` or `0` | off: bit identity with the replay | off |
| `b` or `1`, `a`, `c` | that variant | that variant |

`SARAGOSSA_RUST_NA_EXACT=off` is the kill switch. The replay identity test
(`qwen4_prefill_rows_match_replay`) turns the exact NA off itself.

## Numerical gate: K2

The default is no longer bit-identical to the replay, so it is judged by the
frozen K2 criterion of the campaign (closeness to the accepted baselines, four
prompts, 128 teacher-forced rows each, f32 logits over the 248,320-token
vocabulary). A configuration passes only if, on every prompt:

- `KL(mlxf32-b || X) <= max(KL(mlxf32-b || mlx-b), KL(mlxf32-b || metal))`;
- `agree(X, mlxf32-b) >= min(agree(mlx-b, mlxf32-b), agree(metal, mlxf32-b))`;
- `KL(metal || X) <= floor`, `floor = min(KL(mlxf32-b || metal), KL(mlxf32-b || mlxf32-i))`.

`mlxf32-b` is MLX in f32 on the whole sequence, `mlxf32-i` the same token by
token, `mlx-b` mlx-vlm in bf16 and `metal` the bit-exact saragossa replay.

Run on main 16a06644, rows 256, `SARAGOSSA_RUST_NA_EXACT=b`, Apple M5 Max
(11 Dec 2026). Control: rows 16 with the flag off gives the `metal` bytes on
the four prompts.

| prompt | KL(f32b‖X) | bound | agree X | bound | KL(metal‖X) | floor | max \|X − metal\| |
|---|---|---|---|---|---|---|---|
| court | 0.0038396 | 0.0578207 | 127 | 120 | 0 | 0.0038396 | 0 |
| moyen | 0.0199322371 | 0.0199322375 | 118 | 118 | 1.8e-12 | 0.0199322 | 3.7e-5 |
| code | 0.0058145 | 0.0303695 | 126 | 121 | 2.8e-12 | 0.0048770 | 4.3e-5 |
| long | 0.0035759 | 0.0152938 | 125 | 125 | 1.0e-4 | 0.0036529 | 2.2 |

All three inequalities hold on the four prompts. Greedy agreement with
`metal` is 128/128 on each. On `court` the prefill has fewer than 32 ids, the minimum
of the exact NA, so `X` is `metal`.

## Cost

Per-brick GPU profile of the 4k and 32k prefill at rows 256
(`profile_qwen4_row_prefill`, same stack):

| | 4k off | 4k b | 32k off | 32k b |
|---|---|---|---|---|
| GPU ms/token | 2.063 | 1.512 | 2.415 | 1.574 |
| wall (s) | 8.51 | 6.27 | 79.50 | 52.03 |

DeltaNet drops from 0.648 to 0.292 ms/token and the hyper-connections from
0.381 to 0.235 at 4k; the routed MoE gather is not affected.
