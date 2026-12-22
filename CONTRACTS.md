# Behavioral contracts of the engine

These contracts describe the expected behavior, not an adaptation to current
outputs. Any intentional change must state its reason and its oracle in the
same review. The existing goldens and their tolerances stay frozen.

## LLM and sampling

- **LLM-1 — determinism**: the same logits, parameters and sampler state give
  the same tokens. The state advances by exactly the number of draws consumed.
- **LLM-2 — distribution**: the retained probabilities are finite, positive and
  normalized; top-k bounds the support and top-p keeps the token that reaches
  the threshold. Ties are broken by index.
- **LLM-3 — templates**: roles, content and tool calls keep their order. An
  invalid Gemma history produces an error, not a corrected conversation.
- **LLM-4 — reference**: optimized paths keep their existing CPU oracles,
  goldens and drift criteria. A successful compilation does not demonstrate
  numerical parity.

## Shared SSD prefix cache

- **SSD-1 — isolation**. Sharing requires explicit opt-in. Within the server's
  tenant and namespace, only complete blocks of the independently tokenized
  leading system messages and active tool declarations may reach disk. The
  token IDs must match the request exactly. Private extensions stay out of
  the shared snapshot even when a shorter RAM block seeds publication.
- **SSD-2 — admission**. The model ceiling covers the entire request. The
  K/V guard counts all rows beyond the usable RAM hit, including private
  rows and any DFlash to MTP continuation. Before allocating extension K/V,
  Metal holds the in-place claims and checks the combined cost across layers.
  `KvRows::sole_shared_buffer` requires a single view from offset zero.
  `prefix_kv_in_place` verifies buffer identity, precision and capacity,
  then claims the reserve with `InPlaceClaim::try_after`.
  `qwen_moe_prefill_resident_with_mtp` checks the sum of `extension_kv_bytes`
  before allocation and skips the prefix copy for claimed buffers. In place,
  each new K or V value costs 2 bytes for a shared bf16 view or 4 bytes for
  the f32 write plus 4 for its owned CPU readback. A copied layer includes
  the live prefix and suffix at the destination precision, bounded by the
  buffer capacity for sliding sinks. Published entries share one disk budget
  across engines.
- **SSD-3 — replay**. For the same greedy request, cross-session and
  post-restart reuse must preserve cold output. Only a compatible snapshot
  may count as a hit. Unavailable resident extension disables MTP and
  DFlash sharing.

## Whisper speech recognition

- **STT-1 — coverage**: `WhisperModel::transcribe` processes all 16 kHz mono
  PCM, in contiguous windows of at most 30 s, with no loss and no overlap. Two
  spoken occurrences separated by silence must both remain in the final text,
  in order.
- **STT-2 — silence**: five seconds of zeros must produce an empty text. This
  is a quality criterion required by the real-world acceptance test, still to be measured on
  the local weights; the test does not mask a possible hallucination.
- **STT-3 — stop**: a decoder limit reached without EOT is an explicit error.
- **STT-4 — quality**: the HTTP matrix requires a word similarity ≥ 0.8 and a
  WER ≤ 0.20. The WER is the word-level Levenshtein distance divided by the
  number of reference words, with no artificial cap at 1.

The FLEURS corpus of item 7 remains deferred: see
[its reserved location](tests/fixtures/wer/README.md). No corpus score is
inferred from the embedded voice alone.

## Speech synthesis

- **TTS-1 — usable output**: mono PCM16 WAV, frequency between 8 and 192 kHz,
  complete and non-silent body. Duration ≥ `max(1 s, word count / 5)` for the
  sentences of the E2E matrix. This floor detects gross truncation, without
  claiming to measure intelligibility.
- **TTS-2 — voice**: a CustomVoice case explicitly uses `voice` and a snapshot
  whose `tts_model_type` is `custom_voice`. Accepting the field does not prove
  that the requested voice is used.
- **TTS-3 — stop reasons and intelligibility**: Eos / FrameCap / RepeatFrame,
  final RMS, absence of a plateau and a round-trip WER ≤ 15% are the criteria
  of items 1–6, reserved for the TTS fix branch. They are not claimed as
  delivered by this branch.

## CPU text embeddings

- **EMB-1 — computation**: local loading of the tokenizer and weights, query or
  passage prefix, BERT forward pass, mean-pooling and L2 normalization. No GPU.
- **EMB-2 — oracle**: the one-layer mini-BERT uses two orthogonal directions
  and uniform attention. The 384 coordinates of its result are compared to the
  analytical solution, not to a second run.
- **EMB-3 — transport**: `/v1/embeddings` keeps the order of the inputs and
  their indices, the model name, the JSON shape and the same vectors as EMB-2.
  Scalar and array inputs are exercised by the real local server.

## Inputs and streams

- **WIRE-1 — WAV and multipart**: a hostile input produces an error without a
  panic; the size and frequency limits come before the PCM allocations. The
  server turns decoding errors into HTTP 400 before inference.
- **WIRE-2 — SSE**: splitting the same byte sequence changes neither the events
  nor the success or failure of the parser. `[DONE]` stays identifiable.
- **WIRE-3 — shared code**: the fuzz targets call the public parsers used by
  the server and the measurement client; they do not copy an approximation of
  them.

## Running the acceptance tests

- **RUN-1 — separation**: the ordinary CPU gates download no weights. The
  mini-model is generated in a temporary directory from constants.
- **RUN-2 — strict mode**: `nightly-real.sh` requires the real assets and
  Metal, serializes the tests under gpulock, propagates their exit code and
  rejects a `skip:` reported in the log. A missing model is not a success.
- **RUN-3 — regressions**: proptest seeds are versioned; surviving mutants are
  documented and lead to targeted assertions. No oracle is removed and no
  tolerance is widened to turn a result green.

The [test strategy](docs/TEST_STRATEGY.md) links each contract to its proof and
separates the CPU gates from the acceptance tests that need weights.
