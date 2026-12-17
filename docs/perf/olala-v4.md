# Olala v4 replay files

One invocation per case, as in the Qwen4 teacher-forcing harness. Export
`seq.ids` as decimal IDs separated by commas. Hash the canonical ASCII
comma-join without whitespace or newline (SHA-256, lowercase hex).
For P prompt tokens and R scored positions, feed the prompt followed by
R−1 forced tokens. Row i predicts the next token after P+i inputs.

Use headerless little-endian finite float32 logits in C order [R, vocab],
without softmax or truncation. T writes `torch-tf-logits.f32`, Metal
writes `metal-tf-logits.f32` and CPU writes `cpu-tf-logits.f32`, each
with a JSON sidecar named by appending `.json`. Required keys are
`ids_sha256`, `ids_len`, `rows`, `vocab`, `sha256` (raw logits),
`compute_dtype` (`f32`) and `source`. For T set `source` to `pytorch`,
`revision` to `94836be2ae9bfd5c7c7e7f68f481c9f14f2ee6ea`, `tf32` to
false and `prefill_tokens` to the actual first call length (2 through
min(P, 4096)). Only this first call can contain multiple tokens. Feed
the rest through the cache one at a time, including unscored prompt tokens.

Set `SARAGOSSA_OLALA_DIR` to the checkpoint, `SARAGOSSA_OLALA_DIAG_IDS`
to seq.ids, `SARAGOSSA_OLALA_DIAG_ROWS` to R and `SARAGOSSA_OLALA_DIAG_OUT`
to a fresh output directory for each case and arm.

Run the ignored CPU test `olala_v4_qualify_t` with T and its sidecar next
to `seq.ids`. It matches T's call boundaries with f32 Mamba k/x and reduces
angles only after prefill. `olala_v4_qualify_chunks` also compares 256-row
chunks to a different partition of the same call, checking every expert set,
biased top-k margin and final residual. Use 255, 256 and 257-token prompts.
The CPU sidecar reports KL(T || CPU), top IDs, T margin and CPU routes per
scored row. `min_route` covers inputs since the preceding scored row.
The existing N2 checks require KL < 1e-4, relative L2 error < 0.05 and
identical top IDs at every row. Inspect `failed_rows` even if a dump exists.
These checks do not calibrate the paired v4 judge.

The ignored test `olala_v4_teacher_forced_logits` takes the whole prompt
in one session call. Its sidecar adds `source` ("saragossa"), `fast`
(comma-separated `SARAGOSSA_OLALA_FAST`), `resolved`, `chunk` (256 by default),
`state_mode` ("upstream"), `quant` (0) and `dispatches`.

Run `olala_v4_check_levers` with `--ignored` for a device-free preflight.
Use one process per lever set. E is `weights,reorg`. X adds
`linear,attention,geodesic,router,experts,scan,grouped_experts,attention_tiled`
and leaves `reductions` off. The pilot pins
`SARAGOSSA_OLALA_FAST_ATTENTION_TILED=precise` for X. In `resolved`, the
`attention_tiled` field is `null` for E and `"precise"` for X. All other
fields are booleans. A missing lever or a fast precision override fails
the preflight.

`dispatches` counts `linear_nax`, `tiled_scan`, `grouped_products`,
`tiled_attention_steel` and `tiled_attention_nax` on the ordinary logits
path. Each count is the sum of its `prefill_dispatches` and
`decode_dispatches` deltas. Only multi-row X prefill uses tiled attention.
The KV ring can wrap, so a prompt may use both Steel and NAX.
`projection_paths` records kernel and shape selections, including fallbacks.
