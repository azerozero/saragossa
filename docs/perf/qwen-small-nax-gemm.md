# Small u4 projections of the 35B-A3B on the NA GEMM (bf16×4)

Measurements from 20 November 2026 on an M5 Max, model Qwen3.6-35B-A3B-4bit.

## Change

At prefill, u4 projections with a dimension below 2048 went through the
row-by-row f32 qmv: shared expert (2048→512→2048) and k/v (2048→512). The
floor drops to 512 and these shapes now go through the tiled NA GEMM, with the
f32 lhs split into bf16 hi + lo and the dequantized weights split the same way.

- **bf16×3** (`gemm_nax_coop_qb_tiled_u4_x3`, the one from flint): hi·hi +
  hi·lo + lo·hi. The lo·lo product is dropped.
- **bf16×4** (`gemm_nax_coop_qb_tiled_u4_x4`): all four products. The max
  relative error against the f64 reference goes from 3.1-5.1e-7 to 1.0-1.7e-7
  (`qmm_na_fused_tiled_u4_x4_matches_f32_reference`).

Default: bf16×4 on Qwen MoE only. Dense Qwen, Gemma and flint are unchanged.
Variable `SARAGOSSA_RUST_QWEN_SMALL_NAX_GEMM`:

| Value | Effect |
|---|---|
| unset | bf16×4 on Qwen MoE, nothing otherwise |
| `0` | kill-switch, back to the f32 qmv |
| `1` or `x4` | bf16×4 forced, including Gemma and dense Qwen |
| `x3` | bf16×3 |

## Corpus KL

Protocol `golden::kld::external_kld_qwen36_moe`, 2048 positions. The
per-position KL is exported with `SARAGOSSA_TEST_KLD_DUMP=<file>`. We compute
the paired difference against the default (f32 qmv) and its 95% CI by
bootstrap over positions (10,000 draws).

| Arm | mean_kl | same_top | Paired Δ | 95% CI |
|---|---:|---:|---:|---|
| f32 qmv (before) | 0.010374 | 98.44 % | | |
| bf16×3 | 0.011934 | 98.05 % | +15.0 % | [−0.00025 ; +0.00351] |
| bf16×4 | 0.010030 | 98.58 % | −3.3 % | [−0.00198 ; +0.00129] |
| floor: `PREFILL_LINEAR_BATCH=0` | 0.009755 | 98.58 % | −6.0 % | [−0.00251 ; +0.00124] |
| floor: `PREFILL_ATTN_NAX=0` | 0.011768 | 98.05 % | +13.4 % | [−0.00013 ; +0.00339] |

Two runs of the default are bit-identical.
`PREFILL_LINEAR_NAX=0` and `PREFILL_KV_BF16_STORE=0` do not touch this path:
their KL is identical to the default.

To estimate the floor, we took two perturbations that lose no precision:

- the token-by-token linear recurrence, with the same precision as the
  default;
- f32 Steel attention, more precise than the default.

They move the KL by −6 % and +13 %. Both 95% CIs contain 0.

With the same 95% CI, bf16×3 and bf16×4 therefore stay within the noise.
bf16×3 sits at the upper edge of the floor. bf16×4 stays closest to the
default, and its synthetic error is three times smaller: it is the one that
becomes the default.

## Prefill (ABBA ×3, loadavg < 2, medians)

| Tokens | f32 qmv | bf16×3 | bf16×4 |
|---:|---:|---:|---:|
| 4096 | 1079-1082 ms | 887 ms (−17.8 %) | 907 ms (−16.2 %) |
| 16384 | 5020-5198 ms | 4058 ms (−21.9 %) | 4223 ms (−15.9 %) |

Each variant has its own A arm, hence the two f32 qmv values.

## MTP head

The lowered floor applies to the whole Qwen MoE executor, so it also applies
to seeding the MTP head (batch ≥ 32). The output does not change: greedy
verification stays exact. Only the draft acceptance rate may move; it was not
measured separately.
