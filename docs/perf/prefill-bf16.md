# Dense BF16 prefill: single-product GEMM (Nov. 19, 2026)

Model: Qwen3.8-27B-BF16, on an M5 Max. The kernels are compared with Herbert
(`556fcae`, MIT), which ran the same prefill 2.3 times faster.

## Cause

All dense prefill projections went through
`gemm_nax_bf16_nt_tiled_x2`. This kernel splits the f32 activation into
bf16 hi + lo and does two MMAs per K step. Herbert does only one, on a bf16
activation. A 4096-token prefill is about 199 TFLOP of GEMM:

| Projection | TFLOP |
|---|---:|
| gate/up | 93.5 |
| down | 46.7 |
| linear qkv | 20.6 |
| o/out | 16.5 |
| z | 12.4 |
| q | 8.3 |
| k/v | 1.4 |

Herbert sustained 50 effective TFLOP/s, saragossa 21.

## Change

The single-product GEMM rounds the activation to bf16 once
(`f32_to_bf16`), then multiplies it with `gemm_nax_bf16_nt_bn128` (matmul2d,
64×128 tiles, N-first grid). Accumulation stays in f32. On the 27B, prefill
is 36 to 44% shorter.

It is enabled by default when all these conditions hold:

- it is a projection of a layer in the resident prefill of a Qwen LLM whose
  MLP tails are all dense bf16 (scope `DenseBf16X1Scope`);
- M ≥ 64 rows;
- K and N are multiples of 64, and N is also a multiple of 128.

Everywhere else, the hi + lo GEMM stays in place:

- the MTP head;
- the DFlash drafter;
- Gemma;
- tensors left in bf16 in quantized models;
- decode and verification, even with a
  `SARAGOSSA_RUST_DENSE_BF16_GEMM_MIN_BATCH` floor below 64.

`SARAGOSSA_RUST_DENSE_BF16_GEMM_X1=1` forces the single-product GEMM
everywhere, including these paths. `=0` disables it everywhere.

The bf16 buffer of A (M×K) is cached, one per distinct K (5120, 6144 and
17408 on the 27B). It takes 2·M·K bytes: 142 MB for down_proj at 4096 rows,
285 MB at 8192.

Rejected:

- the double threadgroup buffer of the x2 kernel (PR #261): 6 to 12% slower;
- the N-first grid for the x2 kernel, although bit-identical: 26% slower
  (11.8 s against 9.4 s at 4096 tokens).

## Speed

Wall-clock prefill, head included (`--prefill-only --prefill-repeat 1`).
ABBA ×3 with a fresh process per measurement and load below 2 at launch.
Each cell gives the median of 6 measurements.

| Tokens | hi + lo | X1 | Gain | Herbert |
|---:|---:|---:|---:|---:|
| 512 | 1.117 s | 0.620 s | −44% | 0.467 s |
| 4096 | 9.357 s | 5.509 s | −41% | 3.951 s |
| 16384 | 37.89 s | 24.12 s | −36% | 17.27 s |

The per-section GPU timestamps (`SARAGOSSA_RUST_GPU_TIMESTAMPS=1`) give the
following breakdown over 4096 tokens. The "stage boundary" method
misattributes time between kernels, so these figures are orders of
magnitude.

| Section | hi + lo | X1 |
|---|---:|---:|
| MLP (`tail_dense`) | 6.08 s | 3.49 s |
| linear attention (projections + delta) | 2.31 s | 1.44 s |
| qkv | 0.43 s | 0.24 s |
| o_proj | 0.17 s | 0.10 s |
| causal attention | 0.13 s | 0.13 s |
| norms and gate | 0.08 s | 0.08 s |

About 1.6 s of gap with Herbert remains at 4096 tokens. Half of it is in
the MLP (separate gate and up, f32 SwiGLU), the rest in linear attention,
where the b/a projections (N = 48) go through the scalar qmv.

## Accuracy

We compare the KL of the X1 GEMM against the hi + lo GEMM, taken as the
reference. Each position keeps the top-64 and the remaining mass, with f64
normalization. The test is `golden::kld` in self-comparison.

| Corpus | Positions | Mean KL | Max KL | Top-1 | Greedy 64 tokens |
|---|---:|---:|---:|---:|---|
| 8 chunks of 512 tokens, 256 scored (kld corpus) | 2048 | 7.0e-6 | 5.8e-4 | 100% | 8/8 identical |
| 8 corpus prompts, 64 generated tokens (`--kl-compare`) | 512 | ≤ 3e-5 | — | 99.8% (511/512) | — |
| 4 windows of 2048 tokens + 64 scored (pg1661) | 256 | 1.8e-5 | 4.5e-4 | 100% | 3/4 identical, 1 diverges at the 10th token |
| 4 windows of 8192 tokens + 64 scored (pg1661) | 256 | 2.1e-5 | 4.0e-4 | 98.8% (253/256) | 4/4 identical |

The long windows come from "The Adventures of Sherlock Holmes" (Project
Gutenberg no. 1661, public domain), the same book as the kld corpus. They
are 4 windows spread over the book. The self-compare test was run locally
with `KLD_SELF_TEXT`/`KLD_SELF_PREFIX`, then removed from the PR. Max Δp:
0.012 at 2048 and at 8192.

The bf16 rounding of the activation affects prefill only. M = 1 decode
stays on the f32 qmv. See [greedy-identity.md](greedy-identity.md).

## Opt-in fusions (MLP, b/a)

`SARAGOSSA_RUST_DENSE_BF16_FUSED_MLP=1` computes gate and up in a single
matmul2d dispatch, with SwiGLU as epilogue and H written in bf16. The result
is bit-identical to the X1 path (`dense_bf16_fused_mlp_matches_x1`).

`SARAGOSSA_RUST_DENSE_BF16_LA_BA_GEMM=1` replaces the two qmvs of the b/a
projections with a hi + lo GEMM on `[b; a]`. With both flags active, results
are compared with the default, using the same protocol as above:

| Corpus | Positions | Mean KL | Max KL | Top-1 | Greedy 64 tokens |
|---|---:|---:|---:|---:|---|
| kld corpus, 8 × 512 | 2048 | 1.1e-5 | 1.7e-3 | 100% | 7/8 identical, 1 diverges at the 64th token |
| pg1661, 4 windows of 8192 + 64 | 256 | 2.3e-5 | 3.8e-4 | 98.4% (252/256) | 3/4 identical, 1 diverges at the 43rd token |

The timing gain is not measured yet.
