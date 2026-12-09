# `saragossa serve` conformance

This suite starts a local server and exercises its interfaces with the official
OpenAI and Anthropic SDKs. The contracts cover the JSON received before any SDK
coercion, SDK decoding, minimal content and SSE streams. There are no downloads,
no extra Rust dependencies and no writes to the models.

Run the inference commands below under the operator's GPU lock. The suite does
not take this lock itself. `--list` and the validator tests start no server and
no model, and do not use the GPU.

## Files

```text
tools/e2e/
├── .gitignore           # local reports excluded from the repository
├── README.md
├── contracts.py         # schemas, usage, tools and SSE state machines
├── launcher.py          # local paths, flags and server lifecycle
├── matrix.py            # SDK cases and explicit capabilities
├── run.py               # CLI, selection and JSON/Markdown reports
├── test_contracts.py    # unittest, in-memory fixtures, no server
├── test_sdk.py          # installed signatures and in-memory SDK transport
└── transport.py         # official SDKs and stdlib HTTP/SSE probes
```

Python 3.10 or newer. In a Python environment chosen by the operator:

```sh
pip install openai==3.49.0 anthropic==2.8.0
```

The runner never runs `pip`. It rejects any other SDK version and disables SDK
retries and inherited proxies for local connections. `unittest` provides the
minimal stdlib runner; pytest is not required.

The real signatures of these versions are checked with `inspect.signature` in
`test_sdk.py`, including the `with_raw_response` and `with_streaming_response`
variants: models.list, chat.completions.create, messages.create,
embeddings.create, audio.speech.create and audio.transcriptions.create.
Anthropic 2.8.0 no longer accepts `temperature` as a Python argument of
`messages.create`. The harness passes it in `extra_body={"temperature": 0}` to
keep the same JSON request as the raw HTTP probe, without modifying the original
body. This covers simple responses, tools, unknown-model errors and streaming.

The server requires `Authorization: Bearer` for both APIs. The Anthropic client
is therefore built with `auth_token`, the SDK's official option, rather than
`api_key`, which would emit only `x-api-key`. The `auth_x_api_key_only` case
explicitly checks that the latter method is refused with 401 and reports it as
expected unsupported.

## Running per model

From the repository root, set `SARAGOSSA_BIN` to the path of the already built
local binary, and the variables below to existing local paths. No variable may
contain a remote repository identifier. LLMs are registered through an explicit
`ID=DIR` alias, which avoids the Hugging Face resolver.

| Target | Model | Path variable |
|---|---|---|
| `qwen38` | Qwen3.8-27B u4ls | `E2E_QWEN38_MODEL` |
| `qwen36_moe` | Qwen3.6-35B-A3B MoE | `E2E_QWEN36_MOE_MODEL` |
| `gemma3` | Gemma 3 4B | `E2E_GEMMA3_MODEL` |
| `gemma4` | Gemma 4 26B | `E2E_GEMMA4_MODEL` |
| `e5` | E5 embedder, dimension 384 | `E2E_E5_MODEL` |
| `whisper` | Whisper | `E2E_WHISPER_MODEL` |
| `qwen3_tts` | Qwen3-TTS | `E2E_QWEN3_TTS_MODEL` |
| `audio` | Qwen3-TTS + Whisper, full round trip | both audio variables above |

Target names are campaign profiles; they prove neither the size nor the
quantization of the weights supplied. The operator selects the checkpoints. The
runner reads only the LLM's `config.json`, to detect `model_type=flint`, the
current condition for OpenAI tool support.

**Current server blocker for profiles without an LLM:** the exact options are
`--embed-model DIR`, `--stt-model DIR` and `--tts-model DIR`
(`src/serve/args.rs:112`, `:115`, `:118`). Parsing accepts them without
`--model`, but the selector called afterwards still requires an LLM: see the
confirmed gaps below. These profiles are still launched with only their dedicated
options and fail explicitly with a diagnostic; no dummy LLM or extra loading
hides this defect. Do not read this startup failure as a result about embedding
or audio quality.

```sh
python -I tools/e2e/run.py --binary "$SARAGOSSA_BIN" --target qwen38 --report-dir tools/e2e/reports/qwen38
python -I tools/e2e/run.py --binary "$SARAGOSSA_BIN" --target qwen36_moe --report-dir tools/e2e/reports/qwen36_moe
python -I tools/e2e/run.py --binary "$SARAGOSSA_BIN" --target gemma3 --report-dir tools/e2e/reports/gemma3
python -I tools/e2e/run.py --binary "$SARAGOSSA_BIN" --target gemma4 --report-dir tools/e2e/reports/gemma4
python -I tools/e2e/run.py --binary "$SARAGOSSA_BIN" --target e5 --report-dir tools/e2e/reports/e5
python -I tools/e2e/run.py --binary "$SARAGOSSA_BIN" --target whisper --report-dir tools/e2e/reports/whisper
python -I tools/e2e/run.py --binary "$SARAGOSSA_BIN" --target qwen3_tts --report-dir tools/e2e/reports/qwen3_tts
python -I tools/e2e/run.py --binary "$SARAGOSSA_BIN" --target audio --report-dir tools/e2e/reports/audio
```

The Whisper-only profile also requires `E2E_AUDIO_WAV` (a local WAV file) and
`E2E_AUDIO_TEXT` (the reference transcription). The `audio` profile generates the
WAV itself from a fixed French sentence and passes it to Whisper, without writing
the audio to disk. It checks the JSON and text responses as well as word
similarity: `SequenceMatcher` ratio on lowercase Unicode words, threshold 0.60,
configurable with `--word-similarity`. This score is recorded in the JSON.

A fresh process is started on a free `127.0.0.1` port, with a temporary Unix
socket and a random test API key. The runner waits for `/health`, confirms
authenticated access to `/v1/models`, runs the cases sequentially, and stops the
whole process group with TERM, then KILL after ten seconds if needed. Cleanup
also applies to errors and to Ctrl-C/SIGTERM interruptions. The port is reserved
then released before launch; a collision makes the launch fail rather than pick
another server. The authenticated check with the random key avoids testing a
foreign server.

Default timeouts: 60 s for startup, 600 s per network operation, adjustable with
`--startup-timeout` and `--request-timeout`. Loading is lazy: `/health` does not
guarantee that the weights are already loaded. The first call may therefore use
the whole request timeout. The per-case budget is 256 tokens, except for the
`max_tokens=1` test, and the server cap is 1024.

## AR, MTP and DFlash

The default mode is AR. Inherited `SARAGOSSA_*` and `RETI_*` variables are
removed from the child environment to avoid implicit activation of MTP, a
drafter, an acceptance mode or an experimental preset. Model paths are left
unchanged. The Hugging Face offline variables are enabled.

| Mode | Flags passed to the server | Prerequisites |
|---|---|---|
| AR | `SARAGOSSA_RUST_MTP_DECODE=0`, aucun drafter | all profiles |
| MTP | `SARAGOSSA_RUST_MTP_DECODE=1`, `SARAGOSSA_RUST_MTP_MAX_DRAFT=2`, `SARAGOSSA_RUST_MTP_SIDECAR` | explicit local head, Metal backend |
| DFlash | flags MTP + `SARAGOSSA_RUST_DFLASH_DRAFT_DIR` | MTP head, compatible drafter, `metal,devtools` build |

Set the variables matching the profile:

- `E2E_QWEN38_MTP_SIDECAR`, `E2E_QWEN38_DFLASH_DIR` ;
- `E2E_QWEN36_MOE_MTP_SIDECAR`, `E2E_QWEN36_MOE_DFLASH_DIR`.

Sidecars are local files and drafters are local directories. The explicit
sidecar is required to make campaigns reproducible; it is also a condition of
MoE MTP in `src/serve/mtp.rs`.

```sh
python -I tools/e2e/run.py --binary "$SARAGOSSA_BIN" --target qwen38 --modes ar,mtp,dflash --report-dir tools/e2e/reports/qwen38-modes
python -I tools/e2e/run.py --binary "$SARAGOSSA_BIN" --target qwen36_moe --modes ar,mtp,dflash --report-dir tools/e2e/reports/qwen36-modes
```

The full matrix runs in AR. MTP and DFlash replay the chat subset: simple,
stream, stream with OpenAI usage, max_tokens, stop/stop_sequences and OpenAI
seed + zero temperature. Requests are unconstrained, at zero temperature. The
other profiles carry an expected-unsupported mode status. A missing
sidecar/drafter for an explicitly requested mode is a **configuration failure**,
not a skip.

`mode_verified` checks the MTP/DFlash activation lines and the `decode_path` of
completions: AR accepts `ar`/`batch`, speculative modes require `mtp`. DFlash
uses the server path named `mtp`: its activation is proven by the drafter's load
log, without claiming to measure its acceptance rate or to distinguish each
DFlash step from a possible internal MTP fallback.

## Cases and contracts

Exact inventory, with no SDK, weights or server execution:

```sh
python -I tools/e2e/run.py --target qwen38 --list
python -I tools/e2e/run.py --target audio --list
python -I tools/e2e/run.py --target qwen38 --modes ar,mtp,dflash --list
```

| Endpoint | Options/cases | Checks |
|---|---|---|
| `/v1/models` | `list` | object=list, exact registry, unique IDs, object=model, integer created, non-empty owned_by; empty LLM registry expected on audio/E5 profiles |
| `/v1/chat/completions` | `simple`, `system`, `multi_turn` | id, object, created, model, choice index=0, role, content, finish_reason; Bonjour, SAPHIR instruction, ORCHIDEE memory |
| same endpoint | `max_tokens`, `stop`, `seed_temperature_zero` | consistent integer usage, budget, finish_reason=length; stop taken from a reference response and removed; two identical responses and usages at seed=42/temperature 0 |
| same endpoint | `stream`, `stream_usage` | UTF-8 SSE, JSON chunks, stable id/created, initial delta.role, content, final finish_reason, single final `[DONE]`; final usage and empty choices if requested |
| same endpoint | `n_rejected` | n=2 must fail with HTTP 400 and an explicit error; silent acceptance = FAIL |
| same endpoint | `json_object`, `json_schema` | parsable JSON object for `json_object`; required keys and enums enforced for `json_schema`, greedy and sampled |
| same endpoint | `tools_auto`, `tools_none`, `tools_required`, `tools_named` | selection by capability; required/named must be refused on flint |
| same endpoint | `tools_roundtrip`, `tools_stream` | unique id, type=function, name, JSON/Paris arguments; result correlated by tool_call_id, response containing 17; assembly of indexed fragments |
| `/v1/messages` | `simple`, `system`, `multi_turn`, `max_tokens`, `stop_sequences` | type=message, role, model, blocks, input/output_tokens, stop_reason, correlated stop_sequence; same content checks |
| same endpoint | `stream` | message_start, indexed and ordered start/delta/stop blocks, message_delta, single final message_stop; SSE event = JSON type; final usage |
| same endpoint | `tools_auto`, `tools_any`, `tools_tool`, `tools_none` | auto via prompt; constrained choices/none declared unsupported |
| same endpoint | `tools_roundtrip`, `tools_stream_order` | tool_use id/name/input, correlated tool_result then final response; input_json_delta fragments reassembled and block order checked |
| `/v1/embeddings` | `single_dimensions_l2_float`, `list_dimensions_l2_float` | list/index/order/model, 384 finite numbers, L2 norm at 1 ± 0.001 |
| same endpoint | `dimensions_override`, `encoding_base64`, `usage` | explicit limitations of the current protocol |
| `/v1/audio/speech` | `wav`, `format_mp3/opus/aac/flac/pcm` | audio/wav MIME, non-empty mono PCM16 WAV, not silent, not truncated; other formats marked unsupported |
| `/v1/audio/transcriptions` | `roundtrip_json/text` or `fixture_json/text` | minimal text, MIME, SDK decoding, word similarity; TTS→STT round trip on the audio profile |
| same endpoint | `format_verbose_json/srt/vtt` | explicit limitations |
| chat + messages | `auth_missing`, `auth_invalid`, `model_unknown`, `body_invalid`, `body_type`, `body_excessive` | HTTP 401/404/400, error envelope and type of each API, non-empty message |
| `/v1/messages` | `auth_x_api_key_only` | x-api-key alone refused with 401; Anthropic envelope, expected unsupported |
| unconfigured embeddings/speech/transcriptions | `model_not_loaded` | HTTP 400 and explicit message, valid WAV file for the STT probe |
| server process | `mode_verified`, `lifecycle`, `interrupted` | proof of the requested mode, launch/stop errors, interruption |

For a stream, a stdlib request checks the raw frames, then a second identical
request checks the SDK's official iterator. This makes it possible to verify
`[DONE]`, which the OpenAI SDK hides. The two responses are validated separately.
Additional response fields remain allowed for extensions; required fields, their
exact types and protocol values are checked.

The size probe announces 16 MiB + 1 via `Content-Length` and waits for the
refusal before sending the body. The current contract of `http.rs` is **400**,
not 413. The Anthropic schema is still required on `/v1/messages`, including for
this early refusal.

## Capabilities and known gaps

The following decisions come from the local code and must be reviewed whenever a
PR changes a capability. They are never inferred from a network exception.

- [protocol.rs](../../src/serve/protocol.rs): `json_object` is available,
  `json_schema` constrains required keys and enums.
- [http.rs](../../src/serve/http.rs): the OpenAI tool parser is reserved for
  `model_type=flint`. The Qwen and Gemma families ignore `tools/tool_choice`.
  Their OpenAI tool cases are therefore explicitly not executed/unsupported,
  with the reason on each row. On flint, auto/none, round trip and streaming are
  exercised; required/named are tested as HTTP 400 refusals.
- [anthropic.rs](../../src/serve/anthropic.rs): tools rendered in the prompt and an
  XML/JSON parser are available; `tool_choice` is not deserialized. Auto checks
  implicit selection; any/tool/none are unsupported. A missing tool_use on the
  explicit instruction of the auto test is a content failure.
- [embeddings.rs](../../src/serve/embeddings.rs): float output, fixed dimension,
  no `usage`, no model selection through the `model` field. Vector checks stay
  active; the missing usage capability has its own row.
- [audio.rs](../../src/serve/audio.rs): WAV for synthesis, JSON/text for
  transcription. TTS `response_format` is ignored. PCM exists only through the
  local `stream=true` extension, outside the SDK format contract tested here.

### First real pass: harness and server

The file:line references below match the server code at revision `228a335`. The
harness fixes modify no Rust file.

**Harness defects fixed:** the `TypeError` on `temperature` occurred before the
Anthropic request was sent; it was not a server refusal. Losing the temporary log
also made stops before `/health` unusable. `server_diagnostics` now keeps the
last lines of both outputs.

**Server defects confirmed by the code and consistent with the reports:**

| Case | Defect and local evidence | Check kept |
|---|---|---|
| `/v1/messages`, `body_excessive` | `src/serve/http.rs:761` refuses the body in `read_head`. `src/serve/dispatch.rs:362` goes through `read_or_reject` (`src/serve/http.rs:137`), which calls `send_error` (`src/serve/http.rs:597`) without route information. The envelope lacks the root field `type: "error"` required by Anthropic. | `missing field: type` remains a FAIL. |
| Chat SSE, `stream` / `stream_usage` | `src/serve/protocol.rs:695`, `:755`, `:771` recompute `created_now()` for the usage, final and content/role chunks. `with_id` (`:677`) stabilizes only the identifier. A stream that crosses a second boundary can therefore change `created`, contrary to the OpenAI contract. | Identifier and timestamp are still checked separately; the diagnostic now says which one varies. The Gemma3 report alone did not distinguish them. |
| Chat, `n_rejected` | `src/serve/protocol.rs:16` does not deserialize `n`, and the response builds a single choice (`:568`). `n=2` is silently accepted with a single output. | FAIL if the explicit HTTP 400 refusal required by the campaign does not happen. |
| `e5`, `whisper`, `qwen3_tts`, `audio` alone | `src/main.rs:109` delegates to `serve`; `src/serve/mod.rs:62` always calls `select_if_missing`. `src/serve/model_selection.rs:14` tests only `args.models`, ignores auxiliary models, then refuses a non-TTY stdin (`:18`). | Lifecycle FAIL; command, exit code and log tail in both reports. |

The first pass did not keep the stderr of the four auxiliary startups: the code
proves this blocker, but the next campaign must confirm the actual message of the
binary used. The envelope and SSE stability assertions are covered by local
negative fixtures and have not been relaxed.

The Gemma3 `json_object` failure ("JSON object/content expected") came from the
content: the 4B answered `{}`, a valid JSON object. `json_object` enforces a JSON
shape, not content (grammar in `src/guided/json.rs`), so the test now checks only
the shape. The functional `json_schema` case now requires `city` and `greeting`,
with enums, despite an instruction asking for `{}`. It runs greedy and sampled on
the OpenAI and Anthropic routes (`output_config.format`).

## Reports and exit codes

Each output directory receives `report.json` and `report.md`, rewritten after
each case and at close. The versioned JSON contains the Git revision, required
and verified SDK versions, dates, selection, results and durations. Each row
gives endpoint × option × model × mode, status, `executed` and detail. The
additional `server_diagnostics` field contains, for each mode launched,
`command` (redacted argument list), `ready` (health and authenticated access
confirmed), `returncode` (after cleanup, so possibly the TERM signal sent by the
harness) and `log_tail` (merged stdout/stderr, at most 40 lines from the last
8 KiB). It is filled before the log is deleted, even after an early exit,
timeout, launch error or interruption, and is also rendered in the Markdown.

- **OK**: assertions executed and satisfied.
- **FAIL**: assertion, SDK, transport, timeout, configuration or process at
  fault. A failure does not mask the following ones.
- **UNSUPPORTED (expected)**: capability absent or endpoint outside the chosen
  profile. `executed=false` denotes a static decision; `executed=true` denotes an
  expected refusal that was actually verified. An incorrect refusal becomes FAIL.

Exit code 0 if there is no failure, 1 if there is at least one failure or
interruption, 2 for an invalid CLI. A green result with unsupported rows does not
mean full compatibility. Case results do not record the generated text.
Diagnostics mask the test key, the configured paths and the absolute paths of
local caches discovered by the selector. The temporary server log is deleted at
close; only its redacted tail persists in the local reports. Do not publish raw
local diagnostics.

## Validation without inference and lightweight CI

```sh
python -I tools/e2e/test_contracts.py
python -I tools/e2e/test_sdk.py
python -I tools/e2e/run.py --target qwen38 --suite smoke --list
```

The stdlib tests inject in-memory responses, including truncated streams, wrong
usages, type errors, invalid tool arguments and out-of-order events. They also
check result classification, removal of inherited flags, forced shutdown and
detection of a mode fallback. They cover the options of each auxiliary profile
and the retention of diagnostics for early exit, timeout and process creation
failure. If the SDKs are installed, their official classes decode the fixtures
and their clients are built and closed without a network. `test_sdk.py` binds the
parameters to the installed method signatures and uses the in-memory transport
`httpx2.MockTransport`, already provided by these SDKs' dependencies, to check
the Anthropic JSON emitted and its SSE iterator. Otherwise the SDK checks are
reported as skipped. These tests can run in a CPU CI without installing any
dependency; they are not proof of server conformance.

`--suite smoke` selects the same case objects as the full matrix: models,
simple/max_tokens/stream of both APIs, stream_usage, JSON, n and errors, plus the
unconfigured endpoints. It can be run under the lock on a real model, but **no
synthetic profile loadable by `serve` is currently shipped**.

The mini-model in [state/json_tests.rs](../../src/serve/state/json_tests.rs)
directly builds a `LoadedModel` with `CausalDecoder::from_tensors` and an empty
safetensors catalog; its temporary directory is not a checkpoint loadable by the
CLI. The Anthropic/audio mocks are also internal to the Rust tests. None of these
tests exposes a standalone HTTP server.

To add a true synthetic end-to-end CI later:

1. Export the existing CPU fixture to a complete local checkpoint (config,
   tokenizer, safetensors containing the required tensors), in a temporary
   directory of the CI runner, with no downloaded weights.
2. Add a `synthetic` profile with an explicit `--backend cpu`, with this
   tokenizer's capabilities and suitable deterministic content expectations;
   reuse `Matrix` and the validators, with no Python server simulating `serve`.
3. Expose this profile to `--suite smoke`, then launch the production binary with
   this fixture. The transport, schema, usage, SSE and error tests stay
   identical; semantic assertions need controlled synthetic outputs (the current
   vocabulary `{}`, `<pad>`, `<eos>` cannot produce Bonjour).
4. Publish both reports as CI artifacts and fail the job on a non-zero return
   code. Keep the real-model campaign under the GPU lock for tools, semantics,
   audio and speculative modes.
