# Qwen3.5 decision models (THX-02, pplx-decider, Clef, d3-flash, d3-mini, H2O-Lightning)

`saragossa::decision` exposes the joint Decider of THX-02 (HAL-X-AI/THX-02,
Apache-2.0) and the `d3-code-readout-v1` format of d3-flash (vllm-sr/d3-flash,
Apache-2.0), text only. The format is detected from `decision_config.json`
(`format_id`), otherwise from `joint_config.json`. Vision, the thinker (LoRA +
MTP head) and the Python runtime's splitting of questions into chunks are not
supported and are explicitly rejected. THX-02 follows by default the reading
rules of `runtime.plan` (joint facets, otherwise one reading per question) and
its average over several option orders (`tta`, see below).

## Computation

- Qwen3.5-4B backbone: 24 **causal** gated-delta layers and 8 **non-causal**
  full-attention layers (each query sees the whole sequence, chat suffix
  included). No prefix cache and no temporal chunking: a layer receives all
  positions before the next one.
- Prompt `joint-question-inline-readout-v1`: fixed system, `State:`, then one
  section per question in JSON order, ending with `<|fim_suffix|>`. The special
  tokens in the content are neutralized with full-width angle brackets.
- Readout at the **marker of each question** (not at the last token), after
  the final RMSNorm. `readout.weight` `[255, hidden]` without bias: only the
  first `n` rows are used, then `softmax(z / temperature)` in f32.
- Outputs: `choice` (probabilities, argmax, confidence), `noul` (p(true)),
  `score` (expectation, distribution, legend).

Limit: 2048 tokens, no truncation.

Loading a decision model neither reads nor ties a vocabulary head: the
readout replaces it. A head stored in the weights is discarded after reading.
Measured footprint unchanged compared with the tied head, which already shared
the embeddings buffer (d3-flash 15.3 GiB, THX-02 8.1 GiB).

## Interfaces

```sh
saragossa decide --model-dir DOSSIER < requetes.jsonl
```

One JSON request per document (`{"state": ..., "questions": {...}}`, plus
`tta` and `joint` for THX-02), one JSON response per line. `--cpu` forces the
CPU reference path.
`SARAGOSSA_DECISION_NAX=0` disables the non-causal NAX attention.
`SARAGOSSA_DECISION_GEMM_BF16=0` replaces the bf16 matmul2d GEMM of the
projections (activation rounded to bf16, like Torch bf16) with the NAX
hi + lo GEMM, more precise and about 1.3 times slower. Both paths pass
the oracle; the final norm only processes the marker rows.

Quantized weights (local min-max gs64 requantization, measured against the
oracle): u8 stays within tolerance (gap 0.0067, max KL 1.7e-4) but is slower
than bf16 for lack of a dedicated GEMM; u4 falls outside tolerance (gap 0.10).
bf16 remains the recommended format.

## Oracle

`tests/fixtures/decision/` contains the f32 reference (Torch MPS, Transformers
Qwen3.5 layers with an explicit non-causal mask): 32 short questions
and three prompts of 128, 512 and 2048 tokens. The tolerance
(`tolerance.json`, 0.0122 in absolute probability) is twice the bf16 noise
measured on the same reference plus 1e-6. It was frozen before the first
Rust comparison and is not widened.

```sh
SARAGOSSA_DECISION_MODEL=DOSSIER cargo test --release --all-features \
  decision_real_weight_oracle -- --ignored
cargo run --release --example decision_bench -- DOSSIER tests/fixtures/decision
```

Both commands read the real weights: run them under the GPU lock.

## Averaging over option orders (TTA, THX-02)

THX-02 follows the reading rules of `runtime.plan`, those of the published
scores. `tta` field of the request, default 1 like
`THX02.load(default_tta=1)` of the reference, clamped to 1..=8:

- **joint facet reading** (`engine.facet_joint`): at least two questions, all
  with textual `instructions`, of the same type and with identical criteria
  (up to key order); a single joint reading, `tta` ignored;
- otherwise **each question is read alone** (request `{state, {key: question}}`),
  `noul` and `score` once, a `choice` with at least two options over the first
  `k` distinct orders among identity, reverse, then circular shifts
  `i ↦ (i + s) mod n` (`engine.orders`). With 4 orders and 3 options:
  `012`, `210`, `120`, `201`; with 2 options, only 2 orders exist. The codes
  `A`, `B`... stay in prompt order, only the options move;
- each distribution is put back in the original order by option key, then
  `p_i ∝ exp(mean_j ln max(p_ji, 1e-9))`, renormalized (`engine.geo_mean`).
  Choice, confidence and score are recomputed from this distribution.

`"joint": true` forces the joint reading of all questions in one sequence
(`Decider.decide`, the old behavior), without `tta`. d3 rejects `tta` > 1 and
`joint` (its `permutation_average` is not ported).

Shared computation. The 8 full-attention layers are non-causal: the state rows
see the options that follow them, so no prefix state is reusable beyond the
first of these layers (layer 3). The embeddings and the first three gated-delta
layers of the common prefix would be exact to share, but only account for about
9% of the computation of a reading; this is not done. The readings are instead
**packed into a single prefill** (`CausalDecoder::decision_hidden_packed`):
norms, residual and MLP (about 63% of the weights) process all rows at once,
weights read once; projections, RoPE, gated-delta recurrence and attention stay
sequence by sequence, each with its own positions and a fresh state. On the
oracle, the packed probabilities equal those of separate readings. A pack holds
at most 512 tokens (`SARAGOSSA_DECISION_PACK_TOKENS`, 0: separate readings):
beyond that, the GEMM is already saturated. Provisional measurements (machine in
use, ABBA, 21 repetitions): at 128 tokens, packed TTA=4 175 ms against 209 ms
in four prefills (−16%); two packed readings of 512 oscillate between −8% and
+3% depending on the pass, hence the threshold; packing everything (8,192 rows)
is 11% slower at 2048.

Oracle: `tests/fixtures/decision/tta/`, 12 TTA=4 requests run through
`runtime.plan` with the f32 MPS reference: choice with 2, 3, 4 and 6 options,
a 567-token state, mixed non-facet requests (choice/noul/score, absent
instructions, different criteria) and facets (noul, choice, score).
Frozen tolerance 0.0165 (twice the bf16 noise measured on the TTA=4
probabilities, + 1e-6), unchanged when the requests were added. Readings at
`tta` = 1 are checked by their tokens (subset in the original order), not by
their probabilities: an isolated reading has a bf16 noise of 0.0088 on this
corpus, which this threshold does not cover and which is not widened for it.

```sh
SARAGOSSA_DECISION_MODEL=DOSSIER cargo test --release --all-features \
  decision_tta_real_weight_oracle -- --ignored
cargo run --release --example decision_tta_bench -- DOSSIER
```

## pplx-decider (Perplexity, Apache-2.0)

pplx-decider-flash-v1.2 (Qwen3.5-4B) publishes THX-02's joint protocol v3
(identical `protocol.py`) with the `Qwen3_5Model` config at the top level: no
code of its own. Its `tokenizer.json` carries the Qwen3.5 regex, whereas the
`release-manifest.json` and the runtime (transformers 5.17, `Qwen2Tokenizer`)
use the Qwen2 regex: saragossa replaces it, as for d3 and H2O (combining-mark
probes identical to the reference).

pplx-decider v1.3 (`joint_config` version 4, `joint-chunked-readout-v1`):
`separate` mode only, that of `Decider.decide` and the published scores. One
sequence per question: context (`system`, `State:` and the state, open user
turn) followed by `<|fim_middle|>`, then `Question:`, instructions, options and
`<|fim_suffix|>`, read at the marker; context and question are tokenized
separately. The `isolated` mode (block mask), `tta` and `joint` are rejected.

Oracles (f32 Torch MPS reference of the `Decider`, measured bf16 noise):
`tests/fixtures/decision/pplx-flash-v1.2/` (THX corpus, long prompts, mark
probes): gap 0.0045, frozen tolerance 0.0208;
`tests/fixtures/decision/pplx-flash-v1.3/`: gap 0.0035, frozen tolerance
0.0210. The v1.3 27B shares the flash protocol, but is not measured.

```sh
SARAGOSSA_DECISION_PPLX_FLASH_MODEL=DOSSIER cargo test --release --all-features \
  decision_pplx_flash_v12_real_weight_oracle -- --ignored
SARAGOSSA_DECISION_PPLX_FLASH_V13_MODEL=DOSSIER cargo test --release --all-features \
  decision_pplx_flash_v13_real_weight_oracle -- --ignored
```

## Clef (Cloudflare, Apache-2.0)

`saragossa::decision::clef::ClefModel` ports `joint_schema_model.py` as text
only: **causal** Qwen3.5 backbone (Clef-Flash: 9B), normalized hidden states of
all positions, then `JointSchemaHead` (evidence routing, 4 decoder layers,
per-option score) in f32 on CPU. The prompt (`STATE:`,
`SCHEMA FIELDS:`, one `FIELD` per question, `choice` options sorted by key,
`noul` true then false) is tokenized piece by piece like
`encode_record`; the state is truncated to 16,384 tokens minus the schema. The
lexical rows come from `lm_head`, read on demand. Responses in the SystemOne
format (`round(x, 4)`, `choice` at the first maximum in request order). Images
and videos are rejected.

Accepted deviation: as for the other models, literal special tokens in the
content are neutralized, whereas the reference does nothing; the corpus request
that contains one is excluded from the oracle.

Oracle: `tests/fixtures/decision/clef-flash/`, 16 requests (THX corpus,
model card examples, JSON state, object criteria, combining marks, a
2783-token state): identical tokens, intervals and responses, gap
0.0022, frozen tolerance 0.0090. The head on CPU costs about 1.3 s for
300 tokens (4 threads), against 0.3 s for the backbone.

```sh
SARAGOSSA_DECISION_CLEF_MODEL=DOSSIER cargo test --release --all-features \
  decision_clef_flash_real_weight_oracle -- --ignored
```

## Server

For non-interactive startup, register a chat model alongside the decision
models. With only `--decide-model` or `--systemone-model`, the server still
opens the model picker on a terminal and fails without one. Replace the
two local directories below with your checkpoints. Omit either decision
option if you only need one endpoint.

```sh
saragossa serve --model chat=mlx-community/Qwen3-4B-4bit \
  --decide-model ./models/thx-02 --systemone-model ./models/clef-flash
```

- `--decide-model` exposes `POST /v1/decide`. Send a `Decider.decide` body
  with optional `tta`, `joint` and `model`. The server echoes `model` and
  reads each question separately by default. Set `"joint": true` to opt in
  to joint reading.
- `--systemone-model` exposes `POST /v1/systemone` with the Jev/SystemOne
  body `{model, state, questions}`.

Each decision model loads on its first request.

## d3-flash

Qwen3.5-9B backbone (hidden 4096, MLP 12288), same layers and same non-causal
mask as THX-02. Weights in shards (`model.safetensors.index.json`), `visual.*`
tensors ignored, no vocabulary head. Differences:

- **one sequence per question**, the state repeated in each; prompt
  `d3_format.user_prompt`: `State:`, `Question:`, `Options:` then
  `Reply with only the code of the best option.`, d3's own system prompt;
  `null` or empty state rendered `(empty)`;
- readout at the **last token**; first `n` rows of the f32 readout
  `[255, 4096]`, temperature 1.0; the `token_ids` only validate the
  tokenizer;
- `score` limited to 2 to 10 distinct levels, legend in sorted compact JSON;
  `choice`/`score` confidence = 1 − normalized entropy;
- an invalid or too long question receives `{type, error, message}`
  (`invalid_question`, `max_length_exceeded`) without blocking the others.
  `permutation_average` is not supported.

Oracle: `tests/fixtures/decision/d3/`, 39 questions and prompts of 128, 512
and 2048 tokens, frozen tolerance 0.0184 (twice the measured bf16 noise,
plus 1e-6).

```sh
SARAGOSSA_DECISION_D3_MODEL=DOSSIER cargo test --release --all-features \
  decision_d3_real_weight_oracle -- --ignored
cargo run --release --example decision_bench -- DOSSIER tests/fixtures/decision/d3
```

### d3-mini

d3-mini (vllm-sr/d3-mini, Apache-2.0) publishes the same `d3-code-readout-v1`
format on Qwen3.5-4B (hidden 2560, MLP 9216, two shards,
`tie_word_embeddings=true`, head ignored): no code of its own. The 31 SHA-256
of `MODEL_MANIFEST.json` are verified and its Python files are identical to
those of d3-flash. Oracle: `tests/fixtures/decision/d3-mini/`, same corpus of
39 questions and prompts of 128, 512 and 2048 tokens as d3-flash, frozen
tolerance 0.0133 (twice the measured bf16 noise + 1e-6); measured gap 0.0041.
Measurements (idle Apple M5 Max, 1-min load under 2 before each series, ABBA,
21 repetitions, p50) against Torch MPS bf16 on the same graph: 47 against
72 ms at 128 tokens, 112 against 193 ms at 512, 456 against 781 ms at 2048.

```sh
SARAGOSSA_DECISION_D3_MINI_MODEL=DOSSIER cargo test --release --all-features \
  decision_d3_mini_real_weight_oracle -- --ignored
cargo run --release --example decision_bench -- DOSSIER tests/fixtures/decision/d3-mini
```

## "Letters" reading (H2O-Lightning-4B)

`saragossa::decision::letters::LetterModel` reads one label per option (`A`,
`B`...) in the LM head logits at the last token of the prompt. Only
H2O-Lightning-4B (h2oai/h2o-lightning-4b, Apache-2.0, Qwen3.5-4B) is
supported; images, the `box` question (guided generation), BM25 selection of
long states and the shim's "DI" reread are not supported.

- **Prompt** (`h2o_lightning_shim.Contract.question_prompt`, one sequence per
  question): system from `serve_config.json`, then
  `record: {state}\nquestion: {instructions}\noptions:\nA) name: description...`,
  assistant turn without reasoning and `Answer:` prefill. String state as is,
  otherwise compact JSON; non-textual instructions as
  `json.dumps(indent=1)`, absent: `Answer the question below.`; `noul` reads
  `true` as `A` and `false` as `B`. Same special-token neutralizations
  as d3.
- **Tokenizer**: the model was trained with `Qwen2Tokenizer`, which splits
  with the Qwen2 regex and not that of `tokenizer.json` (combining marks:
  8 of the 24 probes of `tokenizer_contract.json` differ). saragossa replaces
  the regex and requires all 24 probes at load time.
- **Rows**: `label_rows.lightning` (safetensors `lightning-label-rows-1`,
  `W` f32 `[255, 2560]`, one "space + letter" token (`␠A`, `␠B`...) per label,
  no softcap). These are not a dedicated head but the rows of the head tied to
  the embeddings (bit equality verified by the reference); the full head is not
  loaded.
- **Calibration**: `softmax(z / T)` over the requested labels, T per type
  (`choice` 0.75, `noul` 0.8, `score` 0.65, identical in both modes),
  yes/no floor 0; responses in the shim's format (`noul` = p(true), expected
  score and max confidence, normalized choice confidence).
- **Modes**: `"attention_mode": "bidirectional"` (default of
  `two_way.default`, full non-causal layers like d3, 2048 tokens at most)
  or `"causal"` (40,960 tokens at most). An invalid question rejects the whole
  request, without truncation.

Prefix cache, causal mode only (non-causal KV depends on the suffix):
the token prefix common to the questions is prefilled once; each question
extends a copy of the state (KV and gated-delta recurrence, Metal snapshot).
The probabilities are bit-equal to those of full prefills under two measured
conditions: the extension goes through the resident prefill (at least 32
tokens, `prefix_extend_resident_min_tokens`; below that, the row-wise extension
differs), and the prefix and the suffixes both count at least 64 rows
(`DENSE_BF16_GEMM_MIN_BATCH`; below that, the projections go from the bf16 GEMM
to qmv: 63 rows give a gap of 4.8e-3 on the hidden state, exact with
`SARAGOSSA_RUST_DENSE_BF16_GEMM=0`). The shared prefix is therefore bounded by
the shortest question minus 64 tokens. Neither its alignment (prefixes of 3879
to 7910 tokens) nor the chunking of the prefill (8000 tokens, two chunks of
4000) changes a bit. Without a resident prefill (CPU), no sharing.

Oracle: `tests/fixtures/decision/h2o/`, f32 Transformers (MPS) reference in
both modes on 21 requests (d3 corpus, the shim's startup probes, object
instructions, Hindi), bidirectional prompts of 128, 512 and 2048 tokens, and 8
causal questions on a 3986 to 4014-token state; cache bit equality verified on
these 8 questions, on a state of over 8000 tokens and on two identical
questions (bounded suffix). The reference recovers the answers of
`two_way.probe_reference` to within 0.0012 (shim threshold 0.05). Frozen
tolerance 0.0215 (twice the measured bf16 noise, plus 1e-6).

Measurements (idle Apple M5 Max, 1-min load under 2 before each series, ABBA,
against Torch MPS bf16 on the same graph, MPS GEMM ceiling 58 TFLOP/s):
bidirectional p50 48 against 72 ms at 128 tokens, 112 against 193 ms at 512,
453 against 777 ms at 2048. Causal, 100 questions on the 4000-token state:
152 s without cache (1.52 s per question; MPS 173 s), 8.3 s with it (83 ms per
question, ×18; MPS with its own cache 10.1 s), bit-equal probabilities
in both cases (335/335).

```sh
SARAGOSSA_DECISION_H2O_MODEL=DOSSIER cargo test --release --all-features \
  decision_letters_h2o_real_weight_oracle -- --ignored
cargo run --release --example letters_bench -- DOSSIER tests/fixtures/decision/h2o
```

Planned extension: Sieve-31B (LoRA on gemma-4-31B-it) reads the `A`,
`B`... rows of the head at position `Answer: (` at temperature 8.5495, after
Gemma's final softcap; it will need its own rendering, the LoRA merge, the
extraction of the rows from the head and its own oracles. The last-token
readout, the two modes and the causal cache are reused as is.

openjev (27B) will have to provide its own oracles; its configuration and
protocol remain to be checked before any support.

Accepted deviation from the Python references: saragossa neutralizes all
`added_tokens` marked `special` in the tokenizer (21 for THX-02), whereas
Transformers' `all_special_tokens` lists only 9. A user text that contains, for
example, a literal `<|im_start|>` therefore cannot inject a conversation turn;
prompts without a literal special token are identical. The d3 runtime escapes
nothing; saragossa applies the same neutralization to d3's 14 special tokens,
and so does its reference.
