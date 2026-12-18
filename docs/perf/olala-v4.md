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
false and `prefill_tokens` to P. Require P ≥ 2 and P+R−1 ≤ 32,768.
Start with an empty cache and consume the entire prompt in one forward.
Save the returned cache for the R−1 single-token calls, even past EOS.

## PyTorch prefill

The manifest field `prefill` is the plain eager cutoff, fixed at 4,096.
The protocol, calibration plan and long PyTorch sidecars also pin
`torch_prefill` to
`{"mode":"full","plain_through":4096,"query_block":512,"decode":1}`.
Short prompts retain the original eager code and sidecar fields. The
compatibility check for two retired prefill schedules covers only short
pilots with unchanged unrelated scripts. It cannot carry an earlier
downstream protocol into a new pilot.

Above 4,096 tokens, the exporter replaces only the pinned module's
`eager_attention_forward` during prefill. The V mixer still projects and
shifts K/V, scales queries by position, updates the cache once and casts
Q/K/V to bf16 even for f32 T. Each block uses 512 absolute query rows and
all keys. The window covers the entire context, so mask j > i before the
f32 softmax. Keep the upstream scale, tanh softcap, f32 value product and
output cast. Overlap the last block and copy only new rows to avoid a
one-row product at 31,745. This keeps the softmax reduction width fixed.
The arithmetic cost remains quadratic.

At 32,768 tokens a 48-head f32 score tensor takes 3 GiB per block
(192 GiB unblocked), with up to three live during softcap. The boolean
mask takes 16 MiB and expanded K/V take 1.5 GiB together. These figures
exclude weights, cache and other activations. The pinned M/V stack has
no indexer and builds no other prompt-wide square mask. The PyTorch
Mamba-3 scan already bounds its pairwise tensors to 64 × 64 positions.
Its expanded Q and K are linear in length, 3 GiB each at 32k. One prompt
forms one segment. The scan exports the final angle, SSM, rotated K and
raw V. A cached one-token call reads and replaces all four. A second
multi-token call would start that scan from zero.

### Why the cached tail was retired

The 256-token hybrid stepped every Mamba mixer once per token. The code
uses absolute positions, shifts the raw previous K/V across calls and
offsets causal rows by the cached key count. No reset or mask offset error
was apparent. Batching changed the shapes of dense, router and per-expert
products and the width of attention reductions. Small rounding changes
can cross bf16 rounding boundaries or change the top-six experts. The
observed KL reached 4.87e−4 and the largest logit difference reached
0.344 at 4,608 tokens. The aggregate measurements cannot identify the
first diverging layer. A full scan also groups Mamba reductions and
accumulates rotary angles differently from repeated decode steps.

Use the development probe in [CALIBRATION.md](../../scripts/olala_v4/CALIBRATION.md)
to isolate attention blocking from the change in call boundaries.

On four CPU threads, a synthetic attention check used bf16 Q/K/V with
48 query heads, 12 KV heads and width 128. At 6,144 tokens all output
bits matched the pinned eager function (2.84 s blocked, 3.92 s eager).
At 32,768 tokens a fresh process ran one blocked attention call in 74.13 s
with peak RSS of 12.74 GiB. These measurements cover random tensors in a
single attention call. Full-model KL, time and memory require the probe.

## Replay and qualification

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

All splits use upstream state, 256-token chunks, unquantized weights and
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
SHA-256 hashes. Apart from the short-pilot exception above, build a fresh
pilot and rerun E and X after changing any of these files. Earlier
manifests can still be supplied to `--exclude`.
Development arms, including Xp, X1p and X2p, are pilot-only. All launches
discard inherited `SARAGOSSA_*` and `RETI_*` flags before setting the arm.

## Local NAX checks

Run these synthetic tests from the checkout root on a NAX-capable Mac.
The macOS 15 job exercises the grouping plan and fallback. Both precise
products need a local run. Keep the two linear relative L2 lines (N = 64
and 68) and the grouped relative L2 line with the PR results.

```sh
nax_tests() {
  test "$#" -gt 0 || return 2
  rtk proxy python3 -I -B tools/gpulock.py run --owner quality --prio 25 -- \
    nice -n 10 env CARGO_BUILD_JOBS=2 SARAGOSSA_RUST_GPU_TIMESTAMPS=0 \
    SARAGOSSA_RUST_PREFILL_LINEAR_NAX=1 SARAGOSSA_RUST_GATED_DELTA_NAX_HV32=1 \
    SARAGOSSA_RUST_PREFIX_ALIGN=64 \
    cargo test --locked --release --all-features --lib -- \
    --exact --include-ignored --nocapture --test-threads=1 "$@"
}

nax_tests \
  decode_resident::olala::tests::olala_linear_precision_synthetic \
  decode_resident::olala::moe::tests::olala_grouped_experts_synthetic

nax_tests \
  decode_resident::olala::mamba::scan_tests::olala_mamba_tiled_scan_synthetic \
  decode_resident::olala::session_tests::olala_session_reorg_matches_bits_synthetic \
  metal_backend::tests::attention_online::tiled_attention_ring_window_and_softcap_synthetic
```

Check the shared linear-attention backend separately. The Qwen prefill
oracle must print maximum gaps for both hv32 and hv48. The alignment test
must run without a skip message. MTP verification exercises the sequential
capture, replay and tree paths.

```sh
nax_tests \
  metal_backend::tests::gated_delta_nax_matches_naive_oracle \
  metal_backend::tests::gated_delta_nax_unsupported_shape_or_pipeline_falls_back \
  metal_backend::prefill::tests::prefill_resident_aligned_prefix_matches_cold_nax_linear \
  metal_backend::tests::linear_attn_gated_delta_dk128_tg4_matches_scalar_threadgroups \
  metal_backend::tests::linear_attn_gated_delta_seq_dk128_matches_step_loop \
  metal_backend::tests::linear_attn_gated_delta_seq_capture_dk128_matches_step_loop_states \
  metal_backend::tests::linear_attn_tree_kernels_match_chain_per_path \
  metal_backend::tests::rows_exact_linear_block \
  metal_backend::tests::rows_exact_linear_stages \
  decoder::tests::mtp_fixed_depths_match_ar_synthetic
```

## Development before sealing

The downstream request uses `chat_template_kwargs={"reasoning_effort":"none"}`,
greedy decoding, seed zero and 128 generated tokens. Serve renders the same
empty analysis channel for the older `enable_thinking=false` spelling.
The saved pilot contains parsed content and calls. It cannot establish
which raw channel contained the extra prose. Only `final` text is visible
now. Unframed text, unknown headers and broken tool XML cannot become an
answer. The grader ignores `reasoning_content`.

A fixed developer instruction specifies the non-tool answer format.
Arithmetic and code require the exact decimal string. Extraction requires
the exact eight-character hexadecimal value. Strip outer whitespace only,
require a normal stop and reject any calls. Tools require one `reserve`
call, matching typed arguments, no visible text and a `tool_calls` finish.
Truncation always fails. With the pinned tokenizer, the longest expected
replies in the 200-task pilot took 10, 7, 13 and 58 tokens respectively,
including channel framing, formatted tool XML and end of turn.
Inspect `by_kind` for correct counts and finish reasons before using power.
Changing request options or the developer instruction preserves exclusions
by the underlying user task.

Use fresh directories for the short pilot and
[long development run](../../scripts/olala_v4/CALIBRATION.md#long-context-paired-variance).
Rebuild the server and short manifest, export T, replay E and X, judge
with the frozen calibration, rerun both downstream arms and recompute
power. All these artifacts bind the manifest digest. Keep the existing
calibration and replay executable when the numerical paths are unchanged.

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
