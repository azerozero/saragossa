# External references

The Qwen vision reference for step 0 has its own frozen environment and an
exhaustive inventory: see [the vision contract](../../docs/vision-spec.md),
`vision.py` and `test_vision.py`. It runs offline on the CPU, using only
read-only local checkpoints and an existing interpreter under `-I -B`. It does
not adopt the newer versions pinned in `common.py`.

The reference capture scripts use only local, read-only models. They force
offline mode and require `SARAGOSSA_GOLDEN_CAPTURE=1`. Install the versions
pinned in `common.py` in an environment **outside the repository**, then set
`REF_PYTHON` to its interpreter. No script creates this environment.

The files in `tests/fixtures/goldens/` reuse the `.bin`/`.json` pair from
`src/golden.rs`: little-endian f32 for vectors, exact UTF-8 JSON inside the
`.bin` files for structures and texts. The headers contain dtype, shape,
tolerance, date, payload SHA256 and provenance: model, portable path through an
environment variable, snapshot if any, SHA256 of the configs/tokenizers and
the versions actually loaded. Weights are neither copied nor downloaded.
`mlx_sha=not-applicable` distinguishes these Python references from the old
mlx-rs goldens. The text normalization hooks exclude these `.bin` files: adding
a newline to a UTF-8 payload would invalidate its size and its fingerprint.

| Name | Local variable | Reference |
|---|---|---|
| qwen38 | `SARAGOSSA_QWEN38_DIR` | Qwen3.8-27B-u4ls |
| qwen36_moe | `SARAGOSSA_QWEN36_MOE_DIR` | Qwen3.6-35B-A3B-4bit |
| gemma3 | `SARAGOSSA_GEMMA3_DIR` | mlx-community/gemma-3-4b-it-4bit |
| gemma4 | `SARAGOSSA_GEMMA4_DIR` | mlx-community/gemma-4-26b-a4b-it-4bit |
| qwen3_tts | `SARAGOSSA_QWEN3_TTS_VOICEDESIGN_DIR` | Qwen3-TTS VoiceDesign 1.7B 6bit |
| whisper_tiny | `SARAGOSSA_WHISPER_TINY_DIR` | openai/whisper-tiny |
| whisper_small | `SARAGOSSA_WHISPER_SMALL_DIR` | openai/whisper-small |
| embedder | `SARAGOSSA_EMBEDDER_DIR` | intfloat/multilingual-e5-small |

Otherwise the scripts resolve unique snapshots in the local HF cache. For the
two Qwen LLMs, they look for the folder of the same name under
`~/workspace/ai_model`. If there are several snapshots, set the variable
explicitly. The Rust oracles use the variables above and check the fingerprints
before inference. The single `local()` helper skips the comparison if a
variable is missing or empty, or if the directory cannot be found. With
`SARAGOSSA_REQUIRE_REAL_MODELS=1`, these missing preconditions become explicit
errors. The dedicated commands enforce this guard, shared with the real-model
tests. Comparisons that use local assets are `#[ignore]`. Direct tracking of
the templates stays active and reads no model.

## Capture versions

### Gemma 4 q4a8-ls long chat

`gemma4_long.py` produces three distinct references,
`kld/gemma4_long_{1024,2048,4100}`. The checkpoint is
`gemma-4-26b-a4b-it-q4a8-ls`, given by `SARAGOSSA_GEMMA4_DIR`. The SHA256
fingerprints of the safetensors shards are recorded and verified by Rust in a
stream, in addition to the configuration and the tokenizer. No weights are
copied. The short references stay untouched.

The prompts are a literary analysis request in chat and non-repeated prefixes
of `kld/corpus.txt` (same public provenance as the short corpus). The
instruction, the exact text and the IDs are kept. The length includes the local
template envelope. Each reference scores the **first 128 positions after the
prefill**, on the f32 greedy continuation. An early EOS aborts the capture with
an error.

MLX does a single prefill of the whole length, then decodes with a cache.
`set_dtype(float32)` keeps the packed uint32 4/8-bit weights and converts the
floating-point parameters to f32. The script checks the dtypes of the
parameters, the logits and the f32 cache. The embedding factor follows
`kld.py`. It prints the parameter bytes and the MLX peak memory, limits the
allocator to 64 GiB (or to the lower recommended budget) and its cache to
2 GiB. The f32 model is released before the native bf16 weights are reloaded.

The bf16 noise is measured on **each long prompt and the same 128 tokens**,
against its f32 reference. As in `src/golden/kld.rs`, logit normalization is in
f64, the partition is top-64 f32 + remaining mass, and the p99 is the element
`floor(0.99 * (128 - 1))` of the 128 sorted maximum Δp values. The gate keeps
mean KL and p99 Δp <= 1.5 times the local noise, and same_top >= bf16. The
short thresholds are not used as the denominator for this qualification. This
script also pins NumPy 2.5.4 for the f64 metric computation.

With `GPU_LOCK`, `REF_PYTHON` and `SARAGOSSA_GEMMA4_DIR` configured locally:

```sh
export SARAGOSSA_GOLDEN_CAPTURE=1
python3 -I -B tools/gpulock.py run --owner g4ref --prio 5 -- \
  "$REF_PYTHON" -I -B tools/goldens/gemma4_long.py
python3 -I -B tools/gpulock.py run --owner g4ref --prio 5 -- \
  "$REF_PYTHON" -I -B tools/goldens/gemma4_long.py --verify
SARAGOSSA_REQUIRE_REAL_MODELS=1 SARAGOSSA_RUST_PREFILL_RESIDENT_GEMMA4_MAX_TOKENS=4100 \
  python3 -I -B tools/gpulock.py run --owner g4ref --prio 5 -- \
  cargo test --release --offline --locked --lib external_kld_gemma4_long_ \
  -- --ignored --nocapture --test-threads=1
```

`--verify` independently recomputes f32 and bf16, then requires the same f32
bytes, the same tokens, the same bf16 metrics and the same provenance, without
overwriting the files. The six ignored tests force each prefill path with no
fallback and keep the common per-op decode. At 4100 tokens, the resident
candidate must produce five dispatches of the long d512 kernel. The active
tests check the structure, the provenance and the greedy continuation of the
three references without loading a model.

### Pinned distributions

Before any engine import or local load, each script checks its versions with
`importlib.metadata` and rejects any different or missing version:

| Scripts | Pinned distributions |
|---|---|
| All | `transformers==5.22.2`, `tokenizers==0.23.3`, `jinja2==3.1.6` |
| Logits | `mlx==0.32.4`, `mlx-lm==0.32.2` |
| Embedder and Whisper | `torch==2.15.0` |
| Embedder | `sentence-transformers==6.3.0` |

These versions are recorded in the next headers. The captures already produced
stay untouched: their headers do not record tokenizers/Jinja2. Versions
0.23.3/3.1.6 were read from the metadata of the existing capture environment;
they are not retroactive proof of what was run. No script installs a package.
Stdlib check without a model: `python3 -I -B tools/goldens/test_common.py`.

## CPU capture

```sh
SARAGOSSA_GOLDEN_CAPTURE=1 taskpolicy -b "$REF_PYTHON" -I -B tools/goldens/chat_templates.py
SARAGOSSA_GOLDEN_CAPTURE=1 taskpolicy -b "$REF_PYTHON" -I -B tools/goldens/embedder.py
SARAGOSSA_GOLDEN_CAPTURE=1 taskpolicy -b "$REF_PYTHON" -I -B tools/goldens/whisper.py --model whisper_tiny
SARAGOSSA_GOLDEN_CAPTURE=1 taskpolicy -b "$REF_PYTHON" -I -B tools/goldens/whisper.py --model whisper_small
```

Templates: multi-turn conversations, declared tools, call and result, with and
without generation prompt, and thinking when the template supports it. Role
rejections by transformers are recorded as such. Qwen3-TTS has no chat
template in this snapshot: the file records that absence. The direct Gemma3
test restores the BOS supplied by the tokenizer. The `serve` test really calls
`LoadedModel::prompt_encoding` with an unexecuted sentinel decoder, then
compares the encoded IDs with transformers. The cases without generation prompt
and thinking=true only concern the direct test, because `serve` does not expose
them.

Embedder: 20 FR/EN/code sentences, alternating queries and passages, explicit
E5 prefixes, masked mean pooling and L2 normalization. The cache has no
`modules.json`: these modules are built explicitly with sentence-transformers.
Tolerances fixed before comparison: cosine ≥ 0.9999 and max |diff| ≤ 0.001. The
diagnostic gives both measures for each sentence.

Whisper: 16 kHz PCM from `tests/golden/whisper_samples16k.bin`, French forced
as the language. The tiny/small snapshots have no preprocessor/generation
config: explicit Whisper frontend (80 mels, FFT 400, hop 160, 30 s window),
language/task IDs taken from the local tokenizer. Two independent decodes are
captured: greedy without timestamps, and greedy with transformers timestamp
constraints. Both use the suppressions from the local config. Check for version
5.22.2: the fields `suppress_tokens=None` and `begin_suppress_tokens=None` are
replaced by the model's values (`begin_suppress_tokens=[220, 50257]`). Rust
does not have these processors. The `decoding` field of the two initial headers
wrongly says "raw greedy without suppression": this note corrects the reading
of the protocol. The headers and outputs already captured are kept, with no
recapture or adaptation after the discrepancies. The generator now describes
this fallback in the next headers, with the same calls. The segment texts are
the raw decoding of the tokens, timestamp markers included. Text and
non-timestamp tokens are compared exactly in Rust. The target timestamp
tolerance is 0.02 s, one Whisper step. **Timestamp parity cannot currently be
verified**: Rust forces `notimestamps` and its API does not return timestamps.
The active test validates the structure and the grid of the reference, without
claiming a timestamp comparison with the engine. The compared path calls the
encoder then `generate_greedy`, rebuilds the language/task prefix in the test
and limits generation to 128 tokens. **The public `WhisperModel::transcribe`
API is not covered**: a regression in how it builds the prefix can escape this
oracle.

### Provenance of the Whisper audio

The historical PCM comes from the embedded file `assets/voices/reti-fr.wav`, a
copy of
[`12080_11650_000047-0001_enhanced.wav`](https://huggingface.co/kyutai/tts-voices/blob/main/cml-tts/fr/12080_11650_000047-0001_enhanced.wav).
Attribution: **CML-TTS / Kyutai tts-voices**, speaker identified by
`12080_11650`. The
[Kyutai notice](https://huggingface.co/kyutai/tts-voices/blob/323332d33f997de8394f24a193e1a76df720e01a/README.md#cml-ttsfr)
gives [CC-BY 4.0](https://creativecommons.org/licenses/by/4.0/) for this subset
and an "enhanced" denoising by ai-coustics. The speaker's real identity is not
provided in this notice. See also `assets/voices/README.md`.

The SHA256 of the local WAV is identical to the SHA256 published by Kyutai:
`266b428653f25d78dd5dc06d89afdaa26cb377ecd761c27b1e4e9da6639e46d5`.
Verified transformation: mono PCM i16 WAV at 32 kHz, division by 32768 in f32,
then keeping samples 0, 2, 4... with no filter. The 138,880 resulting samples
(8.68 s) are byte-for-byte identical to the golden PCM, SHA256
`1722dd7a13d6814fcd919d628c567f440929590393c49333d1b30842a7e0566e`.
The active test `external_whisper_audio_matches_attributed_voice` proves this
lineage without a model. No audio, captured header or reference text was
replaced or modified.

## GPU logits inventory

The four mlx-lm captures were supplied on 2026-11-11. The inventory
`tests/fixtures/goldens/logits/inventory.json` is exhaustive; the active test
requires each `.bin`/`.json` pair marked `captured`, its SHA256 and its schema.
Deleting a captured file is a failure. The two float32 controls are also marked
`captured`: their presence, the full pair, its SHA256, its schema and the
provenance `float32_control: true` are mandatory. The reader still supports
`pending_capture` for a campaign inventory before its first capture.

| Model | State | Bytes of the bin/json pair |
|---|---|---:|
| qwen38 | captured | 51,989 |
| qwen36_moe | captured | 52,581 |
| gemma3 | captured | 52,885 |
| gemma4 | captured | 53,490 |
| qwen36_moe_f32 | captured | 52,758 |
| gemma4_f32 | captured | 53,841 |

Logits total: **317,544 bytes**, inventory excluded. The outputs were not
recaptured or modified during this correction. The Rust comparison with the new
float32 references is still to be run by the operator.

Capture command for a later, explicitly authorized campaign (it writes
references; do not run it to validate the current captures):

```sh
(
  for model in qwen38 qwen36_moe gemma3 gemma4; do
    SARAGOSSA_GOLDEN_CAPTURE=1 "$REF_PYTHON" -I -B tools/gpulock.py run \
      --owner goldens-reference --prio 10 -- \
      taskpolicy -b "$REF_PYTHON" -I -B tools/goldens/logits.py --model "$model" || exit "$?"
  done
)
```

### Float32 controls for Gemma 4 and Qwen3.6 MoE

The discrepancies observed against the bf16 captures are **7/96 greedy
mismatches for Gemma 4** and **2/96 for Qwen3.6 MoE**. The layer-by-layer
diagnostic provided on `g4rope` attributes these discrepancies to the bf16
precision of mlx-lm and to near-ties in MoE routing; the CPU follows the
float32 mlx-lm reference. This finding motivates a separate strict oracle,
without widening the thresholds.

`--float32` calls `model.set_dtype(mx.float32)` then evaluates the parameters:
floating-point weights and scales go to f32, and packed quantized weights are
kept. The provenance contains `float32_control: true`. The files
`logits/<model>_f32.bin` and `.json` are distinct from the bf16 captures;
without the option, the protocol and the capture names are unchanged.

Capture to be run by the operator, with the local variables from the table:

```sh
(
  for model in gemma4 qwen36_moe; do
    SARAGOSSA_GOLDEN_CAPTURE=1 "$REF_PYTHON" -I -B tools/gpulock.py run \
      --owner goldens-reference --prio 10 -- \
      taskpolicy -b "$REF_PYTHON" -I -B tools/goldens/logits.py --model "$model" --float32 || exit "$?"
  done
)
```

Each file contains six prompts (FR, EN, arithmetic, code, translation, chat
with template), 16 greedy steps even after EOS, prompt and output IDs, top-20
IDs and log-probabilities normalized over the whole vocabulary. The Rust tests
feed the reference prefix after each step to isolate the discrepancies. The
strict oracles (qwen38, gemma3 and the two float32 controls) require the exact
argmax and print its top1/top2 log-p margin; a margin ≤ 0.01 is flagged
`near_tie`, without hiding the failure. The KL is computed over 21 categories
(top-20 reference + remaining mass), threshold 0.02 nat; the maximum Δp over
this partition must be ≤ 0.05. This is not the full-vocabulary KL. The
thresholds are authoritative in `src/golden/logits.rs` (`MAX_KL21`,
`MAX_DELTA_P`); the `tolerance` field of captures made before 13 Nov 2026
keeps the old provisional text (Δp ≤ 0.02).

### Calibration of the KL and Δp thresholds

Measured on 13 Nov 2026. The provisional Δp threshold of 0.02 had never been
validated on GPU. The gate is per step, with no failure tolerated out of 96:
only the maximum counts. Direct proof comes from the conforming dense models:

| comparison | mismatches | KL21 max | Δp max |
|---|---|---|---|
| saragossa / mlx bf16, qwen38 | 0/96 | 0.0017 | 0.028 |
| saragossa / mlx bf16, gemma3 | 1/96 (near-tie) | 0.0033 | 0.039 |

Expected order of magnitude: with all logits rounded to ±½ bf16 ulp (0.0625
for |logit| ∈ [16, 32[), a probability moves by at most δ/2 ≈ 0.031, and the
comparison accumulates two bf16 paths (saragossa and mlx). The threshold
`MAX_DELTA_P = 0.05` keeps about 28% margin over the worst measured value.

Indirect reference: the mlx bf16 capture of Qwen3.6 MoE departs from its own
float32 capture with Δp p50 0.0045, p95 0.037, max 0.22 and KL21 p95 0.0077
(82 steps with a common prefix, `reference_noise.py qwen36_moe`). This model is
a MoE with noisy routing. The script upper-bounds the f32 probability of the 70
ids (out of 1,640) absent from the f32 top-20, which biases its KL downward.
Gemma 4 does not enter the calibration (p95 Δp 0.41, routing near-ties). The
KL stays at 0.02: the conforming models are 6 to 12 times below it. The exact
argmax is still required, near-ties included.

The bf16 comparisons of Gemma 4 and Qwen3.6 MoE become reports of known
discrepancies: each step prints `mismatch`, `near_tie`, `KL21` and `delta_p`,
then a summary counts the mismatches and near-ties and gives the KL/Δp maxima.
They fail if the mismatches exceed 7/96 and 2/96 respectively. KL and Δp are
still measured against the same thresholds, but do not block these two reports.
Read, provenance or execution errors remain failures. An improvement in the
mismatch count is accepted.

## KL on corpus

Protocol inspired by `llama-perplexity --kl-divergence` and by the ratio test
in the AWS Neuron vLLM accuracy guide. Apart from Gemma 4 (see below), `kld.py`
scores 2,048 positions: 8 chunks of 512 tokens from `kld/corpus.txt`, a
public-domain excerpt (Project Gutenberg no. 1661, "A Scandal in Bohemia"),
where the last 256 positions of each chunk are scored. The reference is
float32 mlx-lm; each position keeps the top-64 and the remaining mass. The same
script measures bf16 mlx-lm against this reference: this is the intrinsic noise
of bf16 precision, stored in `kld/<model>_meta.json`.

The Rust oracle (`golden::kld`, 256-token prefill then token-by-token decode)
fails if the mean KL or the p99 Δp of saragossa exceeds 1.5 times that of bf16
mlx-lm, or if its same-top-1 rate is lower than that of bf16 mlx-lm. This
criterion needs no hand-picked absolute threshold.

Gemma 4: the float32 reference applies the canonical embedding scale (√hidden
rounded to bf16, as in transformers and mlx-lm Gemma 3; mlx-lm Gemma 4 would
otherwise keep the exact float32 value). Even so, bf16 and float32 mlx-lm agree
on only 80% of top-1s, against 98 to 99% elsewhere: this model is very
sensitive to precision and the ratios bound little there. Re-rounding a single
component of the float32 reference to bf16 (input or router weights,
attention, MLP, experts or residual) is enough to bring the agreement down to
86-90%.

**Gemma 4 on raw text (13 Nov 2026).** On the corpus, mlx-lm gives a perplexity
of at least 533 (Qwen3.8: 2), and the raw greedy outputs of the goldens loop,
while chat answers correctly. Arbitrated against the Google bf16 weights in
transformers 5.22.2: perplexity around 10⁵ on the same corpus, on CPU as on
MPS, and "The capital of France is" → "a bit is a bit is…"; chat answers
"Paris". So it is the instruct model that does not predict raw text, not a bug
shared by mlx-lm and saragossa.

**Gemma 4 in chat mode (14 Nov 2026).** The Gemma 4 oracle therefore no longer
uses the corpus: its chunks are the 8 prompts of `tools/quant/chat_kl.py`
followed by the greedy answer (192 tokens at most) of the float32 reference,
of which the last 128 tokens are scored, i.e. 1,024 positions. There, bf16
mlx-lm follows float32 on 98.8% of top-1s (80% on the corpus). The
quantization loss against the Google weights is measured separately
(tools/quant/README.md, Gemma 4 section).

Measured on 13 Nov 2026 (M5 Max):

| model | same top-1, saragossa | same top-1, mlx bf16 | mean KL saragossa | mean KL mlx bf16 | KL ratio | p99 Δp ratio |
|---|---|---|---|---|---|---|
| qwen38 (u4ls) | 99.95% | 98.88% | 0.000044 | 0.0016 | 0.03 | 0.18 |
| gemma3 | 100% | 97.85% | 0.0000077 | 0.0016 | 0.005 | 0.08 |
| qwen36_moe | 98.19% | 97.71% | 0.010 | 0.022 | 0.45 | 0.76 |
| gemma4 (chat, 14 Nov) | 99.61% | 98.83% | 0.00015 | 0.0014 | 0.11 | 0.36 |

```sh
SARAGOSSA_GOLDEN_CAPTURE=1 python -I tools/goldens/kld.py --model qwen38
cargo test --release --all-features --lib golden::kld::external_kld_ -- --ignored --test-threads=1 --nocapture
```

## Running the comparisons

Set the variables from the table to the corresponding local snapshots. The
logits filter below selects the six comparisons ignored on macOS with the
explicit `metal` feature. The lock is shared by captures and comparisons.
`REF_PYTHON` designates the existing interpreter; the lock script depends only
on the stdlib.

```sh
# CPU tests without weights or GPU, even on a host that has Metal.
taskpolicy -b cargo test --offline --locked --no-default-features --lib
taskpolicy -b cargo test --offline --locked --bin saragossa external_serve_template_fixtures_parse
taskpolicy -b cargo test --offline --locked --bin saragossa external_serve_rejection_requires_role_category
# Tracking of discrepancies with local tokenizers / CPU embedder:
SARAGOSSA_REQUIRE_REAL_MODELS=1 taskpolicy -b cargo test --offline --locked --bin saragossa external_serve_templates_known_differences_are_stable -- --ignored --nocapture
SARAGOSSA_REQUIRE_REAL_MODELS=1 taskpolicy -b cargo test --offline --locked --release --lib external_embedder_known_differences_are_stable -- --ignored --nocapture
# Strict oracles: templates conform; E5 discrepancy still tracked.
SARAGOSSA_REQUIRE_REAL_MODELS=1 taskpolicy -b cargo test --offline --locked --lib external_chat_strict_parity_matches_transformers -- --nocapture
SARAGOSSA_REQUIRE_REAL_MODELS=1 taskpolicy -b cargo test --offline --locked --bin saragossa external_serve_templates_strict_parity_matches_transformers -- --ignored --nocapture
SARAGOSSA_REQUIRE_REAL_MODELS=1 taskpolicy -b cargo test --offline --locked --release --lib external_embedder_strict_parity_matches_sentence_transformers -- --ignored --nocapture
SARAGOSSA_REQUIRE_REAL_MODELS=1 taskpolicy -b cargo test --offline --locked --release --lib external_whisper_ -- --ignored --nocapture --test-threads=1
# Rust logits comparison: four strict oracles and two bf16 reports.
SARAGOSSA_REQUIRE_REAL_MODELS=1 "$REF_PYTHON" -I -B tools/gpulock.py run \
  --owner goldens-reference --prio 10 -- \
  taskpolicy -b cargo test --offline --locked --features metal --lib golden::logits::external_logits_ \
  -- --ignored --nocapture --test-threads=1
```

To compare only the new strict float32 controls after capture:

```sh
(
  for model in gemma4 qwen36_moe; do
    SARAGOSSA_REQUIRE_REAL_MODELS=1 "$REF_PYTHON" -I -B tools/gpulock.py run \
      --owner goldens-reference --prio 10 -- \
      taskpolicy -b cargo test --offline --locked --features metal --lib \
      "golden::logits::external_logits_${model}_f32" \
      -- --exact --ignored --nocapture --test-threads=1 || exit "$?"
  done
)
```

For the bf16 reports, reuse this loop with
`"golden::logits::external_logits_${model}"` (without `_f32`, keep `--exact`).
The dedicated comparisons require the captures, even if the inventory still
says `pending_capture`; only the read test allows their absence.

No discrepancy authorizes regenerating a reference from Rust or changing the
thresholds. The read tests stay active without local assets.

<a id="suivi-des-ecarts"></a>

## Tracking of discrepancies

The fixes on main (PR #159) resolve the **21 former discrepancies out of 28
templates** and the **5 former discrepancies out of 8 serve cases**. The
`KNOWN_DIFFERENCES` lists in `src/golden/chat.rs` and
`src/serve/state/reference_goldens.rs` are now empty. The references stay
unchanged: the order of JSON keys is kept for tools and calls, and the
Qwen3.8/Qwen3.6 profiles and the Gemma 4 rendering follow main. The two Gemma3
rejections are compared as expected template errors. Direct tracking and the
strict oracle are active, with no weights or local tokenizer.

The serve path calls `LoadedModel::prompt_encoding`, checks the eight exposed
cases and stays ignored because it requires the local tokenizers. Technical
errors are not acceptable discrepancies: a role rejection requires the HTTP
category and the exact role-alternation message. Its parity is expected per
main; this merge without models does not remeasure it.

The embedder still requires only `8/query` (empty query). A discrepancy that
appears **or disappears** makes its tracking fail. Its strict oracle stays
ignored and requires zero discrepancies, with the thresholds unchanged at
0.9999 / 0.001. The Anthropic adapter and the HTTP tool-calling responses are
not covered by these goldens.

## Capture results and historical discrepancies

CPU capture of 2026-11-11: templates **55,651 bytes** (28 cases, including two
Gemma3 rejections, plus the TTS absence finding), embedder **33,175 bytes**,
Whisper **4,322 bytes**, headers included. These historical CPU results are
kept; the logits inventory above replaces the old global pending status.

Before the fixes on main, the direct test found **21 discrepancies out of 28 cases**:

| Model | Discrepancies | Detail |
|---|---:|---|
| Qwen3.8 | 8/8 | The reference assistant history includes an empty think block; thinking=true also adds a system preamble "Reasoning effort is set to xhigh" and opens `<think>`. The direct Rust rendering omits these elements. The four tool cases also diverge on declarations and calls. |
| Qwen3.6 MoE | 5/8 | Generation with thinking=true must open `<think>\n`. On the Rust side, the four tool cases omit the declarations and calls in the `<function=…>/<parameter=…>` format. The other three multi-turn cases match. |
| Gemma3 | 2/4 | Transformers rejects the conversation with a tool role ("Conversation roles must alternate…"), which Rust renders without validation. The two multi-turn conversations match, BOS included. |
| Gemma4 | 6/8 | Thinking=true must insert `<|think|>` in the system turn (two multi-turn cases). The four tool cases diverge on the declaration/call/response blocks and the turn sequencing. The two multi-turn cases with thinking=false match. |

This table keeps the historical diagnosis; these rendering discrepancies are
resolved by main. No reference text was modified. The assertions give the first
diverging byte and both full texts.

The real path `serve::LoadedModel::prompt_encoding` found **5 discrepancies out
of the 8 cases exposed by serve**: the four tool conversations diverge; the
Qwen3.6 multi-turn with thinking=false also diverges, because serve adds an
empty think block to the assistant history while this tokenizer does not. The
Qwen3.8, Gemma3 and Gemma4 multi-turns match after encoding, BOS included. The
binary's fixture read test passes.

Embedder: **19/20 cases pass** (cosine rounded to 1.000000000, max |diff|
≤ 1.9 × 10⁻⁷). Case 8, an empty query with the prefix `query: `, fails: cosine
**0.9545245355935004**, max |diff| **0.056011915**. The reference vector is
kept, as are the initial thresholds 0.9999 / 0.001. The tokenizer loaded
directly from `tokenizer.json` distinguishes `query: ` (IDs
`[0, 41, 1294, 12, 6, 2]`) from `query:` (`[0, 41, 1294, 12, 2]`): the trailing
space produces the token `▁` 6. By contrast, `AutoTokenizer`
(`XLMRobertaTokenizer`, transformers 5.22.2), used by sentence-transformers,
returns `[0, 41, 1294, 12, 2]` for both strings. This tokenization divergence
is verified on the local files; the 19 non-empty cases show a numerical parity
much tighter than the initial threshold.

Whisper-small: text and **34 identical tokens** between the Rust CPU decoder
and transformers. Text obtained by both implementations:
« Elle voyait l'avenir non pas avec terreur, suit était un sentiment vise,
mais avec un dégoût bien rare à son âge. » The wording is kept as transcribed;
it is not a human correction of the audio.
Whisper-tiny: text and **35 identical tokens** as well. Text obtained:
« Elle voyait l'avenir non pas avec terreur, suité t'es un sentiment visse,
mais avec un découpe bien rare à son âge. » Both CPU oracles pass (2/2); no
text/token discrepancy is observed on this excerpt. The timestamps remain an
external reference with no equivalent returned by the Rust API.

Historical checks before the merge, run with `taskpolicy -b`:
`cargo fmt --all -- --check`,
`cargo clippy --all-targets --all-features -- -D warnings` and `cargo build`
pass. The five active read/metrics tests of the library and the one for the
serve path pass. The ignored oracles stay deliberately strict and fail on the
parity discrepancies described above.
The `cargo test --lib` suite also reported a failure in the existing test
`metal_backend::sparse::tests::missing_or_late_proof_never_recycles`, outside
the modified files. Its isolated rerun passes (1/1); the debug run is
therefore not validated.
This debug run was interrupted after nearly an hour of test execution: the
three pre-existing attention-sink CPU oracles were still computing their
references. The comparisons of the new fixtures had all finished.

The full `cargo test --release --lib` suite, run afterwards with no change to
tests or thresholds, passes: **759 passed, 184 ignored, 0 failed**.
The 184 ignored tests include the real oracles launched separately above.
The three attention-sink oracles and the sparse test pass in this profile.


## Tracking validation (no models, 2026-11-11)

Run under `taskpolicy -b`, in offline Cargo mode: fmt, clippy
`--all-targets --all-features -- -D warnings`, build and
`cargo test --no-default-features --lib`: **374 passed, 37 ignored**.
Disabling the default features excludes Metal; no GPU or real weights were
used. The CPU quantization test used three accessors reserved for Metal: it now
reads the same internal data without these accessors, with the same assertions.
The profile without features still emits pre-existing warnings; clippy with all
features passes with warnings treated as errors.

The two serve tests without assets pass (read and rejection category), as do
the four stdlib Python version tests. The seven pinned versions were verified
in the existing capture environment, without any engine import. At that date,
dedicated negative runs confirmed the failure without assets for serve,
embedder and Whisper; the strict chat oracle failed on the 21 discrepancies
then expected. These findings are replaced by the current tracking above.
The numerical comparisons with models remain to be run by the operator.
The 65 capture/reference files present at the start of this correction are
byte-for-byte identical; only the pending manifest is replaced.

## Layer-by-layer diagnostic — Gemma 4 MoE

These tools capture **step 0**: a prefill on the exact prompt IDs, the
activations of all its positions, then the logits of its last position after
softcap (before log-softmax). No tokenizer is called to build the prompt. They
do not generate a continuation.

The golden's JSON is a provenance index; the `prompt_ids` are in the adjacent
UTF-8 `.bin` payload. Extraction verifies its SHA256. Prompt 0 of the Gemma 4
golden contains `[53406, 236764, 2185, 520, 236789, 101652]`.

### Local execution

Set the local paths, outside the public repository:

```sh
export REF_PYTHON=/path/to/venv-ref/bin/python
export GOLD_WORKTREE=/path/to/worktree/tool-gold
export SARAGOSSA_GEMMA4_DIR=/path/to/local-checkpoint
export DUMP_ROOT="$(mktemp -d /tmp/gemma4-layers.XXXXXX)"
```

From the root of the diagnostic worktree, prepare the IDs and the binary
(no inference or GPU, no download):

```sh
"$REF_PYTHON" -I -B tools/goldens/dump_layers_mlx.py \
  --golden "$GOLD_WORKTREE/tests/fixtures/goldens/logits/gemma4.json" \
  --prompt-index 0 --write-ids "$DUMP_ROOT/prompt0.json"
taskpolicy -b cargo build --offline --release --example dump_layers
```

Then run each capture under the operator's lock. The launcher supplied by the
repository can run the three commands sequentially:

```sh
python3 -I -B tools/gpulock.py run --owner gemma4-layers-mlx --prio 10 -- \
  "$REF_PYTHON" -I -B tools/goldens/dump_layers_mlx.py \
  --model "$SARAGOSSA_GEMMA4_DIR" --ids-file "$DUMP_ROOT/prompt0.json" \
  --out "$DUMP_ROOT/mlx"

python3 -I -B tools/gpulock.py run --owner gemma4-layers-cpu --prio 10 -- \
  taskpolicy -b target/release/examples/dump_layers \
  "$SARAGOSSA_GEMMA4_DIR" "$DUMP_ROOT/prompt0.json" "$DUMP_ROOT/cpu" cpu

python3 -I -B tools/gpulock.py run --owner gemma4-layers-metal --prio 10 -- \
  env SARAGOSSA_RUST_PREFILL_RESIDENT_GEMMA4=0 \
  taskpolicy -b target/release/examples/dump_layers \
  "$SARAGOSSA_GEMMA4_DIR" "$DUMP_ROOT/prompt0.json" "$DUMP_ROOT/metal" metal
```

The binary's default backend is `metal`. `cpu` instantiates no Metal executor.
The captured Metal path is the **per-op** prefill, forced by
`SARAGOSSA_RUST_PREFILL_RESIDENT_GEMMA4=0`. The diagnostic bypasses only the
prefix cache and the disk snapshots; it keeps the usual batching/chunking
settings. Captures are aggregated by position if the prefill is split or
tokenwise. The fused resident path, the default up to 4100 tokens, is
explicitly refused, because its sub-steps are not instrumented. This
diagnostic does not qualify the fully resident decode.

On the library side, `CausalDecoder::dump_gemma4_layers(prompt, directory)` is
exposed under the existing `devtools` feature. Observations are limited to the
calling thread and disabled outside that scope. Outputs are copied, with no
replacement of the computations and no dtype change. Models other than Gemma 4
MoE are refused. MLX uses `load_model(Path)` on the local shards, with no
download and no tokenizer loading. Required versions: `mlx-lm==0.32.2`,
`mlx==0.32.4`; NumPy is used for the format and the comparison. The original
methods of `gemma4_text.py` and its modules are wrapped in memory then
restored, without modifying the package.

Compare on CPU, outside the lock:

```sh
"$REF_PYTHON" -I -B tools/goldens/compare_layers.py "$DUMP_ROOT/mlx" "$DUMP_ROOT/cpu" \
  --json "$DUMP_ROOT/mlx-cpu.json"
"$REF_PYTHON" -I -B tools/goldens/compare_layers.py "$DUMP_ROOT/mlx" "$DUMP_ROOT/metal" \
  --json "$DUMP_ROOT/mlx-metal.json"
"$REF_PYTHON" -I -B tools/goldens/compare_layers.py "$DUMP_ROOT/cpu" "$DUMP_ROOT/metal" \
  --json "$DUMP_ROOT/cpu-metal.json"
```

Exit codes: **0** agreement per the thresholds, **1** divergence, **2** invalid
capture. A code 1 is expected during the diagnostic: run the comparisons
separately if the shell uses `set -e`. Existing directories and reports are
never overwritten.

### Measurement points and format

Each directory contains `index.json` and one file per point: IEEE 754
little-endian float32, contiguous in C order, shape `[tokens, width]`. The
logits and `final_norm` keep only the last position, shape `[1, width]`. MLX
BF16 values are converted **after the computation**, only to write the file;
`source_dtype` keeps the observed dtype. `index.json` is written only after a
complete capture. An interruption leaves an incomplete directory, which the
comparator refuses.

| Point | Observed value |
|---|---|
| `embeddings` | Embeddings after multiplication by the Gemma scale |
| `input` | Layer input |
| `attention_input` | After `input_layernorm` |
| `attention_raw` | Attention O projection, before the post-attention norm |
| `attention_out` | After the post-attention norm, before the residual addition |
| `post_attention_residual` | Layer input + `attention_out`; router source |
| `dense_input`, `dense_raw`, `dense_out` | Dense input norm, dense MLP, dense output norm |
| `router_input`, `router_logits` | Normalized router input, scores before top-k |
| `router_indices`, `router_weights` | Experts sorted by ID, softmax weights after per-expert modulation |
| `moe_input`, `moe_raw`, `moe_out` | Experts input norm, weighted sum of the experts, MoE output norm |
| `ffn_sum` | Sum of the normalized dense and MoE branches |
| `ffn_out` | After the shared feed-forward norm, before the residual |
| `pre_scalar` | Post-attention residual + `ffn_out`, before `layer_scalar` |
| `output` | Layer output after `layer_scalar` |
| `final_norm`, `logits` | Final norm and head after softcap, last position |

On the MLX side, `pre_scalar` is the only expression recomputed for
observation: `residual + ffn_out`, in the original dtype. It replaces no value
consumed by the model. Expert indices are integers exactly representable in
f32. The sort affects only the diagnostic copies.

### Reading the results

For each point and layer, the comparator gives: absolute maximum, relative L-inf
error (`max|diff| / max|reference|`), elementwise relative maximum (denominator
bounded by `atol`), global cosine, worst per-position cosine and absolute
maximum on the last position. The JSON report also keeps the position/coordinate
of the maximum, the first position beyond the threshold and the number of
elements beyond the threshold. NaN/Inf, incompatible shapes, missing points and
different prompts are refused, never treated as agreement.

By default, a difference is significant as soon as one element satisfies
`abs(diff) > 1e-5 + 1e-3 * abs(reference)` or a per-position cosine is below
`0.99999`. These **diagnostic** thresholds are configurable through `--atol`,
`--rtol`, `--min-cosine`; they are not a BF16 equivalence contract. Expert sets
are compared exactly, whatever these thresholds. A change of experts prints the
IDs and the margin between the ranked scores k and k+1 for each backend. The
final greedy is printed separately.

The first divergence is searched in layer order, then in the dependency order
above. The dense, router and experts branches share an input and some of their
operations are independent. A divergence at `embeddings` or `input` can
propagate everywhere: this does not show a defect in each following sub-step.
The internal attention sub-operations (Q/K, RoPE, SDPA) are not separated in
this first instrumentation.

To test the BF16 hypothesis, make a separate MLX control capture:

```sh
python3 -I -B tools/gpulock.py run --owner gemma4-layers-mlx-f32 --prio 10 -- \
  "$REF_PYTHON" -I -B tools/goldens/dump_layers_mlx.py \
  --model "$SARAGOSSA_GEMMA4_DIR" --ids-file "$DUMP_ROOT/prompt0.json" \
  --float32 --out "$DUMP_ROOT/mlx-f32"
"$REF_PYTHON" -I -B tools/goldens/compare_layers.py "$DUMP_ROOT/mlx-f32" "$DUMP_ROOT/cpu"
```

This control converts the floating-point parameters and the scales to F32,
keeping the packed quantized weights. It changes the dtype of the whole
forward pass, scale constants included: it is not enough to isolate the router
alone.

### Check without GPU or real model

```sh
"$REF_PYTHON" -I -B tools/goldens/test_layers.py
cargo fmt --all -- --check
taskpolicy -b cargo clippy --offline --all-targets --all-features -- -D warnings
taskpolicy -b cargo build --offline
taskpolicy -b cargo test --offline --lib --no-default-features --features devtools
```

The Rust tests use the synthetic Gemma 4 fixture: they check that the capture
leaves the logits unchanged, covers all points and positions, respects the
residual boundaries and refuses overwriting. Metal is disabled for the library
tests because some existing GPU tests are not ignored.
