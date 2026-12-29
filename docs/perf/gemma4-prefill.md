# Gemma 4 prefill qualification

## Decision applied: resident by default up to 4100 tokens

**Case (c)**: at 4100 tokens, resident **and** per-op both fail against MLX
f32 on the same top-1 guard: **126/128 against 127/128 for MLX bf16**. After #608 (long fallback rounding), the resident 4100 path measures
**127/128**, mean KL 0.000848; see [gemma-ops.md](gemma-ops.md). Their
KL and p99 pass. Both paths pass the three guards at 1024 and 2048 tokens.
Resident therefore introduces no verdict regression relative to per-op on
these three measurements. **The failure at 4100 is pre-existing, shared by
per-op and resident, and must be handled separately.** Per-op cannot serve as
a ground-truth oracle to qualify resident.
The short noise threshold does not apply to the long qualification; even with
the noise recalibrated on the long prompt, top-1 fails at 4100. This does not
show a defect specific to resident and does not justify relaxing the top-1
guard.

The [shared Metal operation tests](gemma-ops.md) track bit identity
against a frozen engine separately from this numerical gate.

On the maintainer's decision, `SARAGOSSA_RUST_PREFILL_RESIDENT_GEMMA4` is
**ON by default up to 4100 tokens inclusive**, chat envelope included;
**beyond that, dispatch uses per-op**. The `=0` kill-switch restores per-op at
any length. This cap matches the length actually exercised; it is **not a
numerical qualification**, nor a guarantee on all shorter prompts. No
threshold is relaxed and no golden is regenerated for this activation.
The positive override `SARAGOSSA_RUST_PREFILL_RESIDENT_GEMMA4_MAX_TOKENS`
stays available; zero, an invalid value or an unset variable keep 4100.
The refusal before embedding/allocation and the error propagation after
admission are unchanged.

| Chat tokens | Path | Mean KL | KL ratio | p99 Δp | p99 ratio | same_top | Verdict |
|---:|---|---:|---:|---:|---:|---:|---|
| 1024 | per-op | 0.000230716059 | 0.095434 | 0.023367565224 | 0.307056 | 127/128 (99.21875 %) | OK |
| 1024 | resident | 0.000188774714 | 0.078086 | 0.020021204803 | 0.263084 | 128/128 (100.00000 %) | OK |
| 2048 | per-op | 0.000970578525 | 0.380340 | 0.054804076179 | 0.560845 | 127/128 (99.21875 %) | OK |
| 2048 | resident | 0.001238943176 | 0.485504 | 0.055583954085 | 0.568826 | 127/128 (99.21875 %) | OK |
| 4100 | per-op | 0.000906119148 | 0.299575 | 0.044342982916 | 0.568522 | 126/128 (98.43750 %) | **top-1 FAIL** |
| 4100 | resident | 0.000942595969 | 0.311635 | 0.044431076360 | 0.569652 | 126/128 (98.43750 %) | **top-1 FAIL** |

Ratios are computed against the bf16 noise **of the same length**, limit 1.5.
Each row scores 128 positions. Per-op decode is shared by both paths, after a
forced prefill without fallback. Resident at 4100 produced exactly five
`(4100, 512)` dispatches of `causal_attention_prefill_long_d512_f32`; per-op
produces none. The mismatches at 4100 are at positions 76 and 82 (zero-based
indices), in both paths.

The real campaign ends with **4 successes and 2 numerical failures kept**
(code 101), in 1123.10 s excluding the MLX capture. The ignored tests at 4100
therefore still fail when run explicitly; no assertion was removed and no
golden was adjusted to saragossa's outputs.

At the earlier OFF decision with an opt-in cap, `cargo fmt --all --
--check`, `cargo clippy --all-targets --all-features -- -D warnings`,
`cargo build` and the release compilation of the tests pass. The three active
tests of the KL references, the bound-parsing test and the five Python tests
of the capture versions also pass. These checks do not hide the two ignored
numerical failures at 4100.
Under the GPU lock, the two tests for admission at 4100/refusal at 4101
before embedding and for error propagation also pass, without any
environment override of the bound.

The CPU test `gemma4_prefill_default_dispatch_and_kill_switch` checks the
default ON, the explicit activation and the kill-switch in isolated
processes: admission up to 4100 inclusive, refusal from 4101. It exercises the
predicate used by dispatch before embedding/allocation, without initializing
Metal. The test `gemma4_prefill_max_tokens_defaults_and_override` keeps the
check of the default cap and its override. The checks for this activation
stay on the CPU; the GPU campaign above is not rerun.

## Long windowed fallback

For a cold, single-block text prefill of 2049–4100 tokens, the 26B-A4B
model's 25 sliding layers have a 1024-token window and use
`windowed_attention_prefill_long_f32` at d256. Its five global layers use
the unchanged d512 kernel.

The ignored `gemma4_long_prefill_logits` test checks routing and measures
drift. Gemma 4 uses `scale = 1.0`, so scaling a finite dot is exact. The
normalized weight still rounds before the V multiply when materialized.
The [two-key d128 witness](greedy-identity.md#long-prefill-rounding-on-metal)
uses a non-exact scale to isolate score rounding.

On the final row of the 3000-token prompt, main (`8859d7f3`) and the
threadgroup implementation (B) both predicted token 2003. Their maximum
absolute logit difference was 0.379703 and KL(main ‖ B) was 0.00116276
nats. KL(reference ‖ main) was 0.033 nats and KL(reference ‖ B) was
0.043 nats. The reference divergences were roughly 30× the divergence
between kernels. This single row cannot rank main and B for accuracy.

The Gemma test uses ordinary AR dispatch with the same chat prompt.
It requires zero reused tokens, checks both dispatch counts and saves
the full final-row logits. Set `SARAGOSSA_GEMMA4_DIR`
to the 4-bit checkpoint and `SARAGOSSA_TEST_PREFILL_LOGITS` to a new file
per revision (262144 little-endian f32 values). Check that prompt ID hashes
match. The local comparison flags a maximum absolute logit difference above
1e-3, full-vocabulary KL(main ‖ candidate) above 1e-8 nats or a next-token
top-1 change. These single-position checks are separate from the 128-position
MLX qualification below.

For the same prompt and final position, `gemma4_long_prefill_reference_logits`
writes a separate file in the same format. It runs per-op f32 CPU attention
in all layers and rejects either long Metal route. Projections still use
Metal. Compare full-vocabulary KL(reference ‖ candidate), maximum absolute
logit difference and top-k set overlap. Differences elsewhere in per-op
and resident execution can affect this comparison.

The ignored `long_prefill_abba` benchmark directly dispatches one head
over all 4096 rows for causal and windowed attention at d128 and d256.
Set `SARAGOSSA_TEST_PREFILL_BASELINE` to the baseline `src/kernels.metal`
file and run the candidate test binary with default fast math. It compiles
both revisions on one device, warms each arm,
then records GPU time for one dispatch per command buffer in 12 alternating
ABBA/BAAB blocks. Flag a geometric mean candidate/baseline time ratio
above 1.01 separately for each shape. These timings exclude model loading
and do not measure end-to-end prefill.

## Independent long reference of 2026-11-14

The historical resident/per-op comparison does not make per-op a numerical
truth. Its non-monotonic failures do not justify a bound at 3000 tokens.
The long qualification now uses **mlx-lm float32 on the same q4a8-ls
weights**, with a bf16 noise measured separately at each length.

The script `tools/goldens/gemma4_long.py` builds three chat prompts of
**1024, 2048 and 4100 tokens, envelope included**: a literary analysis
request and real, non-repeated prefixes of "A Scandal in Bohemia", a public
corpus already used by `kld.py`. It runs a whole prefill, then keeps the
first 128 positions of the f32 greedy continuation. MLX bf16, saragossa
per-op and saragossa resident replay exactly this continuation.

The metrics are those of `src/golden/kld.rs`: f64 normalization, top-64
reference partition + remaining mass, mean KL and p99 of the maximum Δp per
position (index 125 of 128). The gate stays **KL and p99 <= 1.5 × bf16
noise**, with **same_top >= bf16**, without relaxing any threshold or
replacing the short goldens. The denominator is the matching long noise, not
the short noise.

| Chat tokens | MLX bf16/f32 mean KL | MLX bf16/f32 p99 Δp | bf16 same_top | KL limit | p99 Δp limit |
|---:|---:|---:|---:|---:|---:|
| 1024 | 0.002417533340 | 0.076102004155 | 125/128 (97.65625 %) | 0.003626300009 | 0.114153006232 |
| 2048 | 0.002551869460 | 0.097716918224 | 127/128 (99.21875 %) | 0.003827804190 | 0.146575377336 |
| 4100 | 0.003024680852 | 0.077996916379 | 127/128 (99.21875 %) | 0.004537021278 | 0.116995374569 |

Capture and independent `--verify` reproduction were run under the GPU lock,
owner `g4ref`, priority 5, on an Apple M5 Max, 128 GiB. Versions checked:
mlx 0.32.4, mlx-lm 0.32.2, transformers 5.22.2, tokenizers 0.23.3,
Jinja2 3.1.6 and NumPy 2.5.4. The three f32 payloads, the tokens, the bf16
metrics and the provenance reproduce **exactly**.

The model keeps **90 4-bit modules and 236 8-bit modules**, packed uint32
weights: 13,813,448,704 bytes. The floating-point parameters go from
1,578,428,476 bytes in bf16 to 3,156,856,952 bytes in f32, i.e. 15.80 GiB of
parameters in total. f32 logits and caches are checked during the run.
The measured MLX peak is **25,082,660,676 bytes (23.36 GiB)**, under the 64
GiB cap and with a 2 GiB allocator cache. The f32 model is freed before the
bf16 load. No full dequantization of the weights is used.

The `.bin`/`.json` pairs `tests/fixtures/goldens/kld/gemma4_long_*` carry the
SHA256 of the safetensors weights, the configurations, the tokenizer and the
corpus. Rust checks the weights in a stream before each comparison. The six
tests `golden::kld::external_kld_gemma4_long_*_{per_op,resident}` are ignored
by default; the structure and greedy continuation checks stay active without
a model. The capture, reproduction and measurement commands are in
[tools/goldens/README.md](../../tools/goldens/README.md#gemma-4-q4a8-ls-long-chat).

## History: previous decision and internal oracle

**The following sections describe the state before the long MLX
qualification. Their resident/per-op verdicts are not an external gate, and
the empirical bound of 3000 is not a proof of quality.**

### Previous decision of 2026-11-14

Gemma 4 resident prefill is **enabled by default**, on the maintainer's
decision. `SARAGOSSA_RUST_PREFILL_RESIDENT_GEMMA4=0` restores per-op.
Per-op prefill attention is computed in f32 on the CPU, resident on the GPU:
the two paths have valid but different rounding.
**Both paths** are qualified on the short external KL corpus, with the
thresholds and provenance unchanged. A separate long oracle compares resident
against per-op; it is not a long MLX reference.

Resident is eligible up to **3000 tokens in total**, chat envelope included.
`SARAGOSSA_RUST_PREFILL_RESIDENT_GEMMA4_MAX_TOKENS` replaces this bound with
an explicit positive value; zero, an invalid value or an unset variable keep
3000. Beyond it, resident returns `Ok(None)` before the embedding and the
allocations: the caller uses its usual per-op fallback, with no change from
`main`. `SARAGOSSA_RUST_TRACE_PREFILL=1` prints this refusal.
The d512 does not support chunked resident continuation:
`SARAGOSSA_RUST_PREFILL_RESIDENT_CHUNK` therefore does not bound its memory.

**This cap is not a uniform qualification of short prompts.**
The points 256, 512 and 3000 pass, but 64 and 128 fail on top-1, and 1024 and
2048 fail on all three guards in the internal oracle. These failures remain
documented and reproducible; the Gemma 4 kill-switch still allows per-op at
any length. No threshold or golden is modified.

Qualification measurements; the long A/Bs and the decode cover 200 greedy
tokens:

| Check | Result (2026-11-14) |
|---|---|
| q4a8-ls prefill, 1k corpus (1037 chat tokens) | First divergence at token 161 (index 160) |
| q4a8-ls prefill, 4k corpus (4109 chat tokens) | First divergence at token 62 (index 61), no fallback |
| Decode alone, same cache and prefill state | Identical over 200 tokens |
| Short French prompt 4bit, 28 chat tokens | Identical over 32 generated tokens (historical budget) |
| Short q4a8-ls prompt, 45 chat tokens (checked on 2026-11-14) | First divergence at token 4 (index 3) over 200 tokens |
| KL chat oracle, 4bit snapshot, per-op | KL ratio 0.11; p99 Δp ratio 0.36; top-1 99.61 % |
| KL chat oracle, 4bit snapshot, resident | KL ratio 0.09; p99 Δp ratio 0.34; top-1 99.61 % (bf16: 98.83 %) |
| Long per-op/resident oracle, 4bit snapshot, 4109 tokens, 128 positions | **FAIL**: KL 0.0035143076 (ratio 2.535884); p99 Δp 0.1014514138 (ratio 1.451535); top-1 98.4375 % |

The initial run of the long oracle under the lock confirmed five
`causal_attention_prefill_long_d512_f32` dispatches at 4109 tokens. The KL
exceeds the limit 0.0020787474 (maximum ratio 1.5); the p99 stays under
0.1048387415. Top-1 is also below the bf16 guard of 98.828125 %. **Long
qualification is therefore not achieved.** The test stays ignored in ordinary
CI and fails when run explicitly on this checkpoint. No threshold was
adjusted. The old cap of 4096 limited allocations; it did not prove the
numerical quality of that range. The additional measurements and the cap
reduction are detailed below.

The tests `gemma4_prefill_reference_kld_per_op` and
`gemma4_prefill_reference_kld_resident` share the computation and thresholds
of `golden::kld::external_kld_gemma4`: mean KL and p99 Δp at most 1.5 times
the bf16 noise, top-1 at least equal to that of the bf16 reference. Their
chunks of 216–224 tokens, of which 128 positions scored in forced decode,
give **prefills of only 88–96 tokens**. They cover the short kernel, neither
mid (>256) nor long d512 (>2048). They require the local weights, check their
SHA and refuse an unavailable resident path. They therefore do not replace
the long coverage of the old 1k/4k identity assertions.

`gemma4_prefill_long_per_op_kld_resident` uses a prompt of 4096 corpus tokens
before the chat envelope (~4100 in total). It records in memory 128
distributions of the per-op path (f32 CPU attention), then replays the same
tokens after the resident prefill, without fallback. Per-op decode is shared
by both runs so as to compare the effect of the prefill and of its KV. It is
the internal equivalent of a record/compare, with the golden's metrics:
top-64 + remainder partition, mean KL and p99 of the maximum probability gaps
per position. The limits are `MAX_NOISE_RATIO` (1.5) times
`mlx_bf16_noise.mean_kl` and `mlx_bf16_noise.p99_delta_p` of the JSON payload
`tests/fixtures/goldens/kld/gemma4_meta.bin`, authenticated by
`gemma4_meta.json` through the golden loader; the same top-1 guard is kept.
This test accepts the local checkpoint given by `SARAGOSSA_GEMMA4_DIR`: the
per-op reference and the candidate share the same weights. It does not
compare these weights to the MLX golden. A thread-local trace, recorded after
the dispatch and also printable under trace, must prove that
`causal_attention_prefill_long_d512_f32` ran at the full prompt length.
The per-length tests below also cover the mid path on real weights, with the
same guards.
No threshold or golden is modified.

The diagnostics `gemma4_prefill_ab_1k/4k` keep the comparison of the 200
tokens and print the first divergence; their success does not qualify
quality. Strict identity is still tested for decode alone over 200 tokens. For
the short prompt (32 corpus tokens, 45 with the chat envelope), an attempt at
strict identity over 200 tokens fails at token 4. The test
`gemma4_prefill_ab_short` keeps its diagnostic over the 200 tokens, with no
numerical tolerance threshold.
The historical oracle
`qwen_loader::gemma4_tests::gemma4_resident_prefill_tokens_match_per_op`
keeps its strict identity assertion on the French prompt
"Explique en français, en deux phrases, pourquoi le ciel est bleu."
with its unchanged budget of 32 generated tokens (identity checked over the
32 tokens for a prompt of 28 tokens); it now also checks that the prompt,
chat envelope included, stays under 64 tokens.

The long causal kernel covers the global d512 heads: each thread accumulates
two independent columns. This variant is separate from the historical d128/
d256 kernel. It materializes the score and the weight in f32 like the mid
kernel to avoid fast-math contractions at these boundaries; their bit
equality is tested at 256 and 257 tokens. The CPU oracles keep the 5e-4
threshold at lengths 2048, 2049 and 4109.
Any Gemma 4 resident execution error, d512 included, is reported to the
caller; it does not silently rerun per-op. The test
`gemma4_resident_prefill_propagates_execution_error` injects an inconsistency
and also checks the dispatch that could trigger this fallback.
`gemma4_resident_prefill_token_limit_before_embedding` checks admission at
the bound, the refusal just beyond it before embedding, then the per-op
fallback.
`gemma4_prefill_max_tokens_defaults_and_override` covered the default 3000 of
the time (4100 today) and the parsing of the override.

### Historical diagnostic by length and by variant

Measurements on the snapshot `mlx-community/gemma-4-26b-a4b-it-4bit`
`efbeee6e582ebfd06abc9d65e90839c4b5d2116b`, under the GPU lock, on
2026-11-14. The configuration and tokenization SHAs match the golden's
manifest. The lengths shown include the 13 tokens of the chat envelope; the
tests check their exact length. The new 1024 point therefore differs from the
historical greedy diagnostic at 1037 tokens. The 4109 oracle keeps exactly the
prompt of the initial long test.

Each oracle scores 128 positions after the prefill, replays the per-op tokens,
and keeps the per-op decode on both sides. The thresholds are unchanged: mean
KL <= 0.002078747419919901; p99 probability delta <= 0.10483874146608464;
top-1 >= 98.828125 %. The calibration comes from the authenticated payload
`kld/gemma4_meta`, without replacing a golden.

For the 4109-token ablations, a single per-op reference is recorded and
reused across candidates, with the f64 bits of the log-probabilities, the
top-64 ids and the forced tokens kept. The prompt and the reference flags are
checked before the replay. This temporary diagnostic transport is not part of
the shipped test: the latter always recomputes its reference. The f32 GEMM
case on both sides has its own reference.

- Extended mid: only the body of `causal_attention_prefill_long_d512_f32` is
  replaced by that of mid through `SARAGOSSA_RUST_KERNELS_PATH`, with
  `scores[4128]` and the matching guard. The other sources are identical.
- f32 KV: `SARAGOSSA_RUST_PREFILL_KV_BF16_STORE=0`.
- Requested chunking: `SARAGOSSA_RUST_PREFILL_RESIDENT_CHUNK=1024`, keeping
  `SARAGOSSA_RUST_PREFILL_CHUNK=0` for the reference.
- f32 GEMM candidate: strict scope limited to the candidate prefill, without
  changing the reference or the decode.
- f32 GEMM on both sides: `SARAGOSSA_RUST_QMM_NA=0`,
  `SARAGOSSA_RUST_QMM_NA_FUSED_TILED=0` and
  `SARAGOSSA_RUST_QMM_NA_GS128=0`; single-row decode stays in f32.
- Per-op globals: five d512 global layers in per-op, 25 resident sliding
  layers; the fully resident control is also submitted layer by layer.

| Total length / variant | Mean KL | KL ratio | p99 Δp ratio | Top-1 | Result |
|---|---:|---:|---:|---:|---|
| 64 | 0.0006723507 | 0.485160 | 0.684431 | 98.4375 % | FAIL |
| 128 | 0.0011947210 | 0.862097 | 0.445878 | 98.4375 % | FAIL |
| 256 | 0.0006214619 | 0.448440 | 0.528758 | 100.0000 % | OK |
| 512 | 0.0007905451 | 0.570448 | 0.711504 | 99.2188 % | OK |
| 1024 | 0.0084968743 | 6.131246 | 2.613435 | 98.4375 % | FAIL |
| 1024, f32 GEMM candidate only | 0.0037073627 | 2.675190 | 1.903402 | 98.4375 % | FAIL |
| 2048 | 0.0041084255 | 2.964592 | 1.574993 | 96.0938 % | FAIL |
| 3000 | 0.0014868029 | 1.072860 | 0.896341 | 99.2188 % | OK |
| 4109 | 0.0035143076 | 2.535884 | 1.451535 | 98.4375 % | FAIL |
| 4109, extended mid | 0.0035143076 | 2.535884 | 1.451535 | 98.4375 % | FAIL |
| 4109, KV bf16 disabled | 0.0035143076 | 2.535884 | 1.451535 | 98.4375 % | FAIL |
| 4109, requested chunking at 1024 | 0.0035143076 | 2.535884 | 1.451535 | 98.4375 % | FAIL |
| 4109, per-layer control | 0.0035143076 | 2.535884 | 1.451535 | 98.4375 % | FAIL |
| 4109, per-op d512 globals | 0.0028323905 | 2.043820 | 1.258485 | 98.4375 % | FAIL |
| 4109, f32 GEMM candidate only | 0.0080728107 | 5.825246 | 3.119315 | 96.8750 % | FAIL |
| 4109, f32 GEMM on both sides | 0.0000296535 | 0.021398 | 0.102223 | 100.0000 % | OK, modified reference |

The ratios are not monotonic in length: each length ends the corpus at a
different place and determines its own forced continuation. The failures at
64 and 128 concern top-1 only (126/128). The success at 256, 512 or 3000
therefore does not uniformly qualify all shorter prompts. No additional
tolerance is applied to these cases.
The extended mid and the per-layer control reproduce exactly the metrics of
the standard resident at 4109. Moving only the five global layers to per-op
reduces the KL, but still fails on KL and top-1: these layers therefore do not
suffice to explain or fix the drift.
The success of the f32 GEMM on both sides is a separate diagnostic: reference
**and continuation** change; it does not suffice to qualify a candidate
against the standard reference.
With this reference unchanged, moving only the candidate to f32 worsens all
three metrics: this change is not kept as a fix.
At 1024, it reduces the KL but still fails all three guards.

The traces of the default, of KV bf16 disabled and of the requested chunking
show `rows=4109 chunk_rows=4109 chunks=1 kv_bf16_store=false`: these two
flags do not change the effective path. bf16 storage only applies to chunked
prefill, which d512 currently refuses. They therefore cannot be the cause of
this failure. The long kernel already accumulates in f32; replacing it with
the extended mid fixes nothing.

The precise cause is not isolated to one operator. The measurements show a
sensitivity to the GEMM path/to the rounding of the full prefill, also present
before the long threshold of 2048, and not a monotonic growth with length. No
local fix tested satisfies the oracle with its reference unchanged. The cap is
therefore brought down to 3000, the largest passing point measured in this
series; the default and the parsing of its override are tested. The long
oracle stays ignored with its known failure, as do the failing short points.

### Historical validation under the GPU lock, no benchmark

After changing the default to 3000, a replay without a bound override and
with the reference recomputed reproduces exactly the metrics of the 3000
point. The 12 targeted tests for flags, admission/refusal at 3000/3001, error
propagation, Gemma kernels and the KL guard also pass under the lock.
`cargo fmt --all -- --check`, Clippy on all targets/features with
`-D warnings`, `cargo build` and the release compilation of the tests pass.
The ignored numerical failures in the table remain known limits.

Build before taking the lock:

```sh
cargo fmt --all -- --check
cargo clippy --all-targets --all-features -- -D warnings
cargo build
cargo test --release --lib --no-run
```

For KL, set `SARAGOSSA_GEMMA4_DIR` to the **reference 4bit** snapshot
identified in `tests/fixtures/goldens/kld/gemma4.json`. The q4a8-ls does not
have the same provenance: do not bypass the SHA check to use it here.
These two tests qualify short prefills only:

```sh
python3 -I -B tools/gpulock.py run --owner gemma4-kl --prio 10 -- \
  env SARAGOSSA_REQUIRE_REAL_MODELS=1 SARAGOSSA_RUST_PREFILL_RESIDENT=1 \
  SARAGOSSA_RUST_PREFILL_CHUNK=0 SARAGOSSA_RUST_PREFILL_RESIDENT_CHUNK=0 \
  cargo test --release --lib \
  decoder::tests::gemma4_oracles::gemma4_prefill_reference_kld_ \
  -- --ignored --nocapture --test-threads=1
```

The long oracle runs once, without a benchmark. The bound is explicitly raised
to 4128 to let the chat envelope through; this does not change the default
3000 of the time. The test fails if its prompt falls outside [4096, 4128] or
if the long d512 kernel is not dispatched. Set `SARAGOSSA_GEMMA4_DIR` to the
weights to qualify (for example the same 4bit snapshot):

```sh
python3 -I -B tools/gpulock.py run --owner g4fix --prio 5 -- \
  env SARAGOSSA_RUST_PREFILL_RESIDENT=1 SARAGOSSA_RUST_PREFILL_CHUNK=0 \
  SARAGOSSA_RUST_PREFILL_RESIDENT_CHUNK=0 SARAGOSSA_RUST_TRACE_PREFILL=1 \
  SARAGOSSA_RUST_PREFILL_RESIDENT_GEMMA4_MAX_TOKENS=4128 \
  cargo test --release --lib \
  decoder::tests::gemma4_oracles::gemma4_prefill_long_per_op_kld_resident \
  -- --ignored --exact --nocapture --test-threads=1
```

To reproduce the per-length series, reuse the long command, replacing its
filter with
`decoder::tests::gemma4_oracles::gemma4_prefill_per_op_kld_resident_N`,
with `N` in `64 128 256 512 1024 2048 3000`. Keep the override at 4128 for
the diagnostics beyond 3000. To check the shipped default (4100), see the
section on the current decision. The numerical failures in the table are
expected; do not confuse them with an admission refusal.

The persistent ablations use the same long command, adding a single setting at
a time: `SARAGOSSA_GEMMA4_ORACLE_GEMM_F32=1`,
`SARAGOSSA_GEMMA4_ORACLE_GLOBAL_PER_OP=1` (or `control`), or
`SARAGOSSA_RUST_PREFILL_KV_BF16_STORE=0`. For chunking, replace
`SARAGOSSA_RUST_PREFILL_RESIDENT_CHUNK=0` with `1024`. The
`SARAGOSSA_GEMMA4_ORACLE_*` flags only concern tests; no layer selection or
extra GEMM override ships in production.
The extended mid variant is a local substitution of Metal source described
above, without modifying the shipped kernels.

The external oracle can also be used in two separate processes:

```sh
for resident in 0 1; do
  python3 -I -B tools/gpulock.py run --owner gemma4-kl --prio 10 -- \
    env SARAGOSSA_REQUIRE_REAL_MODELS=1 SARAGOSSA_RUST_PREFILL_RESIDENT=1 \
    SARAGOSSA_RUST_PREFILL_RESIDENT_GEMMA4="$resident" \
    SARAGOSSA_RUST_PREFILL_CHUNK=0 SARAGOSSA_RUST_PREFILL_RESIDENT_CHUNK=0 \
    cargo test --release --lib golden::kld::external_kld_gemma4 \
    -- --ignored --exact --nocapture --test-threads=1
done
```

The identity of the short French prompt also uses the historical 4bit
snapshot (resolved in the local HF cache):

```sh
python3 -I -B tools/gpulock.py run --owner gemma4-short --prio 10 -- \
  env SARAGOSSA_REQUIRE_REAL_MODELS=1 SARAGOSSA_RUST_PREFILL_RESIDENT=1 \
  SARAGOSSA_RUST_PREFILL_CHUNK=0 SARAGOSSA_RUST_PREFILL_RESIDENT_CHUNK=0 \
  cargo test --release --lib \
  qwen_loader::gemma4_tests::gemma4_resident_prefill_tokens_match_per_op \
  -- --ignored --exact --nocapture --test-threads=1
```

Then set `SARAGOSSA_GEMMA4_DIR` to the local **q4a8-ls** checkpoint for the
identity and the A/B diagnostics. The tests run each prefill once, without a
snapshot or prefix cache, then exactly 200 tokens without early stop on EOS.
The long prompts are built from the versioned KL corpus, truncated to
1024/4096 tokens before the chat envelope. Decode is compared separately to
per-op from the same cache and the same final prefill state. The filters
separate the two provenances: do not run the whole module with a single
q4a8-ls checkpoint.

```sh
for test in gemma4_decode_identity_200 gemma4_prefill_ab_short \
            gemma4_prefill_ab_1k gemma4_prefill_ab_4k; do
  python3 -I -B tools/gpulock.py run --owner gemma4-greedy --prio 10 -- \
    env SARAGOSSA_RUST_PREFILL_RESIDENT=1 SARAGOSSA_RUST_PREFILL_CHUNK=0 \
    SARAGOSSA_RUST_PREFILL_RESIDENT_CHUNK=0 \
    SARAGOSSA_RUST_PREFILL_RESIDENT_GEMMA4_MAX_TOKENS=4128 \
    cargo test --release --lib "decoder::tests::gemma4_oracles::$test" \
    -- --ignored --exact --nocapture --test-threads=1
done

python3 -I -B tools/gpulock.py run --owner gemma4-kernel --prio 10 -- \
  cargo test --release --lib causal_attention_prefill_long_d512 \
  -- --nocapture --test-threads=1

python3 -I -B tools/gpulock.py run --owner gemma4-error --prio 10 -- \
  cargo test --release --lib gemma4_resident_prefill_ \
  -- --nocapture --test-threads=1
```

These commands check quality, targeted identity and the paths executed; they
run no benchmark.
