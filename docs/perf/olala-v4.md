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

## Registered arms

Both splits use upstream state, 256-token chunks, unquantized weights and
`reductions` off. E keeps the shipping default `weights,reorg`. X is the
pilot's Xp and adds
`linear,attention,geodesic,router,experts,scan,grouped_experts,attention_tiled`.
The three precision fields in `resolved` are `null` for E and `"precise"`
for X. The other fields are booleans.

The two Olala GEMMs remain opt-in. Enabling either with a boolean or the
lever list selects split bf16 activations. Explicit `fast` selects a
single plane. At 4096 tokens the two precise GEMMs together reduced
measured prefill throughput from 3030 to 2748 tok/s (about 9%).

`build_v4.py` runs `olala_v4_check_levers --ignored --nocapture` in a fresh
process per arm without opening a device. It checks the resolved precision,
chunk and quantization and records the actual script, replay and server
SHA-256 hashes. Build a fresh pilot and rerun E and X after changing any
of these files. Earlier manifests can still be supplied to `--exclude`.
Development arms, including Xp, X1p and X2p, are pilot-only. All launches
discard inherited `SARAGOSSA_*` and `RETI_*` flags before setting the arm.

## Dispatch checks

The judge checks all seven counters in `dispatches`, `prefill_dispatches`
and `decode_dispatches`. E and every decode have zero accelerated dispatches.
For each chunk of X prefill the expected counts are

| Counter | 1 row | 2–31 rows | 32–256 rows |
|---|---:|---:|---:|
| `linear_nax` and `linear_precise`, each | 0 | 0 | 216 |
| `grouped_products` and `grouped_precise`, each | 0 | 72 | 72 |
| `tiled_scan` | 0 | 29 | 29 |
| `tiled_attention_nax` | 0 | 7 | 7 |
| `tiled_attention_steel` | 0 | 0 | 0 |

The sealed prompts fit the 32768-token KV window. Pilot runs can split
the seven attention dispatches between Steel and NAX. `projection_paths`
records kernel and shape selections, including fallbacks.
