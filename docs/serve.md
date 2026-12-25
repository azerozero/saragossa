# HTTP API

[Start the server](../README.md#serve-the-same-model) with the alias `chat`.
Check the [model matrix](../README.md#model-support) for family-specific limits.

## Endpoints

| Endpoint | Purpose |
|---|---|
| `GET /health` | Liveness probe |
| `GET /ready` | Unauthenticated readiness probe: 200 when configured models are ready, otherwise 503 with a JSON reason |
| `GET /v1/status` | Version, uptime, model load state and counters, memory and admission snapshot. Requires authentication on TCP. |
| `GET /v1/models`, `GET /v1/models/{id}` | Served models |
| `POST /v1/chat/completions` | OpenAI-compatible chat (SSE or not), `response_format`: `json_object`, `json_schema`, `logprobs` / `top_logprobs` |
| `POST /v1/completions` | Legacy Completions, scoring only (`echo: true`, `max_tokens: 0`): per-token logprobs and perplexity |
| `POST /v1/responses` | Text and function calls (JSON or SSE), in-memory `store` + `previous_response_id` |
| `GET`/`DELETE /v1/responses/{id}`, `GET /v1/responses/{id}/input_items` | Read or delete a stored response (see [Responses](#responses)) |
| `POST /v1/messages` | Anthropic Messages compatibility and `tool_use` |
| `POST /v1/messages/count_tokens` | Anthropic token count of a Messages body |
| `POST /v1/audio/transcriptions` | Whisper STT (multipart `file`: WAV, MP3, M4A/AAC, OGG Vorbis/Opus, WebM Opus, FLAC; `json`/`text`/`srt`/`vtt`/`verbose_json`, SSE `stream=true`, opt-in `--stt-model`) |
| `POST /v1/audio/translations` | Whisper speech-to-English (same multipart and formats, no `stream`; see [docs/stt-streaming.md](stt-streaming.md)) |
| `POST /v1/audio/transcriptions/stream` | Whisper STT with incremental input (chunked PCM, see [docs/stt-streaming.md](stt-streaming.md)) |
| `POST /v1/audio/speech` | Qwen3 TTS (JSON → `response_format` `wav`/`pcm`, chunked with `stream: true`; opt-in `--tts-model`; see [Details](#streaming-audio-over-http)) |
| `POST /v1/audio/diarization` | Who speaks when (opt-in `--diar-model`, see [docs/diarization.md](diarization.md)) |
| `POST /v1/audio/enhance` | DeepFilterNet3 denoising, duplex HTTP; also `GET /v1/audio/enhance/ws` (WebSocket), HTTP/2 and WebTransport variants (opt-in `--enhance-model`, see [docs/voice-isolation.md](voice-isolation.md)) |
| `POST /v1/embeddings` | e5-small embeddings (opt-in `--embed-model`) |
| `POST /v1/decide` | Decision model, `Decider.decide` body (opt-in `--decide-model`) |
| `POST /v1/systemone` | Clef decision model, SystemOne body (opt-in `--systemone-model`) |
| `GET /v1/realtime` | Voice loop over WebSocket, OpenAI Realtime GA subset: `audio/pcm` in (16/24 kHz) and out (24 kHz), `server_vad`, barge-in (needs `--model`, `--stt-model`, `--tts-model` and the `ws`, `stt`, `tts` features) |

`/ready` and `/v1/status` stay available during inference. Readiness requires
at least one configured model, including non-chat models. All chat models
requested with `--preload` must be loaded. Lazy aliases count as ready before
the first request.

On TCP, `/v1/status` uses the same API key as `/v1/models`. Each model reports its `id`,
`family` (`qwen4` for Flash-Next), `loaded` state across engines, configured
`engines`, and the last observed `speculation` path (`ar`, `mtp`, or `dflash`;
null until known). Its `counters` accumulate finished generations (`requests`,
`prompt_tokens`, `generated_tokens`) and `speculative.proposed`/`accepted` when
the adapter returns them. Audio and scoring requests are not counted. Counters
survive eviction but reset on restart or removal of the alias. Memory reports the
existing process footprint as `resident_bytes` (null when unavailable) and the
configured `headroom_bytes`; admission reports `connections.in_use`/`max` and
`queue.depth`/`max`. These are snapshots, not reservations for a future request.

## Connections and authentication

By default, the server runs one LLM engine thread. See
[multiple engines](perf/serve-multi-moteur.md) for `--engines`. Transcription
and diarization share one queue. Synthesis has its own queue, so long speech
requests can run alongside transcription or chat. Set
`SARAGOSSA_SERVE_AUDIO_LANES=0` to restore one serial engine. The default
read deadline is 30 s per connection and the default `max_tokens` ceiling
is 4096.

The default Unix socket (`/tmp/saragossa-serve.sock`, mode 0600) relies on
file permissions. TCP requires a bearer token. Set `SARAGOSSA_API_KEY` in
the server environment and supply the same secret to the client. Avoid
the deprecated `--api-key` option because `ps` can expose its value.

### Network access

To listen on loopback, run

```sh
export SARAGOSSA_API_KEY=change-me
saragossa serve --port 8081 --model chat=mlx-community/Qwen3-4B-4bit
```

TCP listens on `127.0.0.1` unless you pass `--host IP`. A non-loopback
address such as `0.0.0.0` or `::` exposes plain HTTP, including the bearer
token, prompts and audio. For remote clients, keep the server on loopback
and terminate HTTPS at a proxy. For example, run Tailscale Serve in a
second terminal on the same host.

```sh
tailscale serve --bg --https=443 http://127.0.0.1:8081
```

Use `https://<name>/v1` as the client's base URL and the bearer token as
its API key.

## Responses

`POST /v1/responses` accepts client-provided history. JSON and SSE preserve the
same text/function-call order. Replay all output items in `input`, then append
`function_call_output` items associated by `call_id`; assistant text between
calls and results is accepted.

Like OpenAI, `store` defaults to `true`: each completed or incomplete response
is kept **in memory only** (never on disk, lost on restart), with its full
input context. `GET /v1/responses/{id}` returns it, `DELETE` removes it and
`GET /v1/responses/{id}/input_items` lists the input items (`limit` 1-100,
default 20, `order` `desc` by default, `after` cursor). A new request with
`previous_response_id` replays the stored inputs and outputs before its own
`input`, turn after turn; `instructions` are not carried over. The replayed
prompt extends the previous one, so the block prefix cache reuses its KV.
The store is shared by all engines and bounded: `--responses-store-mib N`
(default 64, `0` disables it and every response reports `store: false`),
at most 1024 responses, 24 h each, least recently used evicted first; a
single response larger than the cap is not stored and reports `store: false` (in SSE, only in the final event). An unknown, expired or
deleted id returns 404 on the read routes and 400
(`param: "previous_response_id"`) on `POST`. Send `store: false` to keep a
response out of memory.

This example uses `jq` to pass the first response ID to the next request.

```sh
S=/tmp/saragossa-serve.sock
ID=$(curl -fsS --unix-socket "$S" http://localhost/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{"model":"chat","input":"My name is Ada."}' | jq -r .id)
curl -fsS --unix-socket "$S" http://localhost/v1/responses \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"chat\",\"input\":\"What is my name?\",\"previous_response_id\":\"$ID\"}"
curl -fsS --unix-socket "$S" http://localhost/v1/responses/$ID/input_items
curl -fsS --unix-socket "$S" -X DELETE http://localhost/v1/responses/$ID
```

Tools run in non-strict mode when `strict` is omitted, `null`, or `false`.
Every tool in the returned response explicitly includes `"strict": false`.
`strict: true` returns HTTP 501 with `error.param: "tools[i].strict"` (the
zero-based tool index): constrained argument generation is not implemented.
The supplied schema guides the prompt and parser but is not a generation guarantee.

At the output token limit, the response becomes `incomplete`. Closed items keep
their status; only the text item still open at truncation becomes `incomplete`.

## Structured output (`json_object`, `json_schema`)

`POST /v1/chat/completions` accepts `response_format: {"type":"json_object"}`.
The output is constrained by a byte-level JSON automaton in the sampler:
mandatory root object, strings/escapes/numbers/booleans/null and nested
structures. End-of-turn is only admissible after the root object closes.

Only these guided requests switch to the CPU sampling path (logits read
back, then masked before sampling). Requests without `response_format`, or with
`{"type":"text"}`, keep the existing resident/GPU path.

For schema-constrained content, use:

```json
{"response_format":{"type":"json_schema","json_schema":{
  "name":"greeting", "strict":true,
  "schema":{"type":"object","properties":{"greeting":{"enum":["Bonjour"]}},
            "required":["greeting"],"additionalProperties":false}
}}}
```

`json_schema` uses llguidance CPU masks in both greedy and sampled generation,
including SSE. Anthropic Messages accepts the equivalent
`output_config: {"format":{"type":"json_schema","schema":{...}}}`.
Invalid or unsupported schemas return HTTP 400. `strict` may be omitted, `true`
or `false`; all accepted schemas are enforced. This does not enable strict tool
calling. `stop` is rejected for guided output.

Supported keywords: `type` (including nullable unions), `properties`, `required`,
scalar `enum`, `items`, `additionalProperties`; `title`, `description`, `default`
are annotations. The root must have `type: "object"`. Other keywords are rejected,
including `$ref`, `$defs`, combinators, bounds, `pattern` and `format`.
See [schema output and dependency decision](serve-json-schema.md) for limits,
tokenizer handling and the Rust 1.88 version pin.

JSON limits: the automaton guarantees JSON grammar (surrogate pairs `𐀀`
included) but not a number's magnitude beyond `f64`; in non-streaming mode, an
object left unclosed at the `max_tokens` budget raises an error rather than
returning truncated JSON; in SSE, the deltas stay a valid JSON prefix and an
unclosed object ends with an `error` event of type `incomplete_json`, without the
normal `[DONE]`.

## Log-probabilities and perplexity

Like the OpenAI API, reported values are the **model's** log-probabilities:
`log_softmax` of the raw logits (final softcapping included), before
temperature, top-k, top-p or a JSON grammar. The emitted token still follows
the requested sampling distribution.

- Chat: `{"logprobs": true, "top_logprobs": 3}`. `top_logprobs` above 20, or
  without `logprobs: true`, returns HTTP 400. Each SSE chunk carries the
  logprobs of the tokens whose text it delivers; tokens with no visible text
  yet (UTF-8 fragment, held-back stop) ride on the next content chunk or on a
  last empty content chunk before the final one. `bytes` are the raw token
  bytes (a partial UTF-8 token keeps its fragment, `token` then reads `\xNN`).
- Responses: `include: ["message.output_text.logprobs"]` and/or
  `top_logprobs` fill `output_text.logprobs` and the `logprobs` of
  `response.output_text.delta` / `.done` events.
- Scoring: `POST /v1/completions` with `prompt`, `echo: true`, `max_tokens: 0`
  and `logprobs: N` (0 to 20) returns the legacy
  `choices[].logprobs.{tokens, token_logprobs, top_logprobs, text_offset}`
  (first token `null`, no context) and the extension field
  `choices[].perplexity = exp(-mean(token_logprobs[1:]))`, `null` for a
  single-token text. Tokenization matches `saragossa kl-eval` (special tokens,
  BOS included); `text_offset` counts characters of `text`, special tokens do
  not advance it. Generation through this endpoint returns HTTP 501.
  Scoring runs the unchunked per-op prefill, whose attention is quadratic:
  texts longer than 8192 tokens (or the model context) return HTTP 400, and
  the memory guard refuses a score whose K/V, attention scores and states do
  not fit with HTTP 503, before any allocation.

Cost: requests without `logprobs` keep their path unchanged (resident decode,
one command buffer per token, on-device argmax or sampler, MTP/DFlash). A
`logprobs` request is served by a dedicated autoregressive loop: speculative
decoding (MTP, DFlash) and light-batching are bypassed, each step reads the
logits row of the target model (unified memory, no copy) and computes
`log_softmax` plus the top-k on CPU. Greedy tokens are identical to the default
path; sampled tokens use the CPU sampler and may differ from the GPU sampler
for the same `seed`.

## Sampling and request fields

`POST /v1/chat/completions` honours `temperature`, `top_p`, `top_k` (temperature
first, then top-k, then top-p on the scaled distribution), `seed` (signed i64,
reinterpreted as u64 in two's complement; absent or null defaults to `0`),
`stop` and `max_tokens` / `max_completion_tokens`. Unseeded sampling stays
reproducible.

- Qwen ChatML, Gemma 4 and Olala accept `{"enable_thinking": false}` in
  `chat_template_kwargs`. Qwen inserts an empty `<think>` block. Olala also
  accepts `{"reasoning_effort": "none"}` in its place. Either form closes
  Olala's analysis channel in the prompt. Only `final` text appears in
  `message.content`. Analysis and tool calls use `reasoning_content` and
  `tool_calls` respectively. The server rejects `true`, mixed switches and
  unknown keys. Flint and Gemma 3 refuse any explicit switch.
- `stream_options: {"include_usage": true}`: like the OpenAI API, a final
  chunk with `"choices": []` and `usage` precedes `data: [DONE]`; all preceding
  chunks carry `"usage": null`. Null or empty options are tolerated, including
  `include_usage: null`; options are ignored for non-streaming requests.
  The final usage chunk also carries `timings`: `prefill_ms`, `decode_ms`,
  `total_ms`, `prompt_tokens`, `generated_tokens`, `decode_tokens`, and
  `reused_prefix_tokens`. These are final measurements; streaming response
  headers describe the start of the stream and retain zero decode placeholders.
- `min_p`, `presence_penalty`, `frequency_penalty` and `repetition_penalty`
  are not implemented: only their neutral value (`0`, `0`, `0`, `1`) is
  accepted, anything else returns HTTP 400 `invalid_request_error` (permanent
  request error).
- `logprobs: true` with `top_logprobs` (0 to 20) returns OpenAI's
  `choices[].logprobs.content[] = {token, logprob, bytes, top_logprobs}`, and
  `delta.logprobs`-style `choices[].logprobs` in SSE chunks. See
  [Log-probabilities and perplexity](#log-probabilities-and-perplexity).
- Each completion logs `prompt_tokens=…` on stderr. Setting
  `SARAGOSSA_SERVE_LOG_PROMPT_FINGERPRINT=1` also logs `prompt_fnv1a64=…`
  (FNV-1a 64 of the prompt ids as little-endian `u32`) to verify ingested ids.
  This is **off by default**: the fingerprint can identify a known prompt.
  The competitor benchmark launcher enables it explicitly.

## Warm cache (block-wise prefix cache)

The generic server cache is per engine. With multiple engines the server
disables the decoder's shared internal prefix cache and TTS prefill memo.
[Flash-Next](design/configuration.md#flash-next-resident-prefix-cache) uses
a separate, opt-in cache that requires a named session and one engine.

The generic cache splits prompts into 256-token blocks, hashed as a chain (SHA-256 of
`previous_hash ‖ tokens`): a prefix only reuses state if the **entire upstream
chain** is identical. Each block boundary retains both the CPU prompt state
**and** its **Metal snapshot** (KV plus the resident linear-recurrent GDN state),
reloaded as-is on a hit, so only the suffix is prefilled. The cache is a
128-block LRU; the `x-saragossa-reused-prefix-tokens` header reports the reuse.

For a multi-user frontend, send `x-saragossa-session: <id>` on
`/v1/chat/completions`; otherwise the OpenAI `user` field serves as the session
key. On `/v1/messages`, the Anthropic shim uses the same header, then falls back
to `metadata.user_id`. The key derives the root of the hash chain: two distinct
sessions share no blocks, and `x-saragossa-reused-prefix-tokens` then reports only
intra-session reuse. Without a key, the historical root and the global namespace
are unchanged.

A session key partitions cached state. Any caller with access to the
socket or the shared TCP bearer can claim a session ID. For mutually
untrusted clients, use separate servers or authenticate at a gateway that
assigns session IDs.

An opt-in [persistent SSD prefix cache](serve-prefix-ssd.md) survives RAM
eviction and server restarts. Enable it with `--prefix-cache-ssd-dir DIR` and
`--prefix-cache-ssd-gib 32`; the guide covers integrity, priority eviction and
32k/128k restart measurements.

## OOM guard + LRU model pool

- **Predictive OOM guard**: projects the process footprint (`phys_footprint`
  from Mach) plus the cost of the next allocation against the lowest of three
  ceilings: a static cap, host memory minus headroom, and the recommended Metal
  working-set. On a projected overshoot it first evicts cache blocks, then
  models; otherwise it refuses the request (HTTP 503). A refused STT/TTS lane
  asks the main engine to evict an idle LLM and retries once; the main engine
  only serves that request between jobs, so while it is generating the lane
  answers 503 after 2 s.
- **LRU model pool**: up to two resident models at once; loading one more evicts
  the least recently used.

The warm cache, model pool and OOM guard are all tunable through environment
variables; see [`src/runtime_flags.rs`](../src/runtime_flags.rs) for the exact
names and defaults (block size, LRU capacity, pool size, host headroom, static
memory cap, …).

## Streaming audio over HTTP

CustomVoice accepts `voice` (default: `serena`, case-insensitive). An OpenAI
voice name absent from the model (`alloy`, `nova`...) falls back to Serena and
returns `X-Saragossa-TTS-Voice-Fallback` with the requested name, in WAV and in
streaming alike; the cause is logged on stderr. Any other unknown voice returns
HTTP 400 listing the model's voices. VoiceDesign and CustomVoice use the snapshot's sampling with a
deterministic seed; `seed` selects it per request. See the
[TTS generation policy](tts-generation.md) for the parameters, the greedy
flag of the oracles and the stop reasons.

`POST /v1/audio/speech` returns the full WAV by default (`stream` absent or
`false`). The explicit extension `{"input":"Hello.","stream":true}` emits each
batch as soon as it is decoded, over HTTP/1.1 `Transfer-Encoding: chunked`,
without `Content-Length`. The de-chunked body is **raw signed 16-bit
little-endian mono PCM, with no WAV header** (`Content-Type: audio/pcm`). The
codec's native rate is given by `X-Saragossa-Audio-Sample-Rate` (usually
24000 Hz); each sample uses the same conversion as the WAV. `model` is still
accepted and has no effect. `stream: true` alone selects this PCM format.

`response_format` follows the OpenAI names: `wav` (default without `stream`)
and `pcm` (raw s16le mono, rate in `X-Saragossa-Audio-Sample-Rate`), complete or
streamed. `{"response_format":"wav","stream":true}` streams a WAV whose RIFF
and data sizes are `0xFFFFFFFF` (unknown length). `mp3`, `opus`, `aac` and
`flac` return HTTP 400: no pure-Rust encoder is bundled. `stream_format:
"audio"` is accepted, `"sse"` returns 400; `speed` and `instructions` are
ignored.

The existing audio cap and `SARAGOSSA_TTS_MAX_FRAMES` apply to both modes. In
streaming, `X-Saragossa-TTS-Frame-Limit-Reached` is an **HTTP trailer**,
announced by `Trailer` and sent after the zero chunk. Complete responses
carry it as a header.
`X-Saragossa-TTS-Stop-Reason` follows the same transport and distinguishes
`eos`, `repeat` and `cap`. A client that ignores trailers does not get this
information. An error after the response has started closes the stream without a
terminal chunk: the client must treat that body as incomplete. A disconnect
stops synthesis at the next failed write. The engine stays serial, with the
existing socket backpressure and write timeout; no detached audio producer is
created.

Codec streaming uses fixed batches of **4 frames** (about 320 ms), adjustable
with `SARAGOSSA_TTS_STREAM_LOT`, only when its CPU and GPU contexts are truly
incremental (VoiceDesign and x-vector cloning). The CPU fallback, including
`SARAGOSSA_TTS_CODEC_GPU=0`, and ICL cloning re-decode the prefix: their
thresholds stay doubled after the first batch. Fixed batches avoid doubling the
generation wait between emissions; they guarantee neither a constant attention
cost over its history nor an RTF below 1.

## Profiles, GPU sharing and reload

`serve` reads an optional TOML profile (`--profile FILE|exact|fast|low-mem|throughput`,
`--set section.key=value`). `saragossa config print` shows setting origins.
See the [Qwen4 FAST caveat](acceleration-defaults.md#profiles).

To keep the Mac usable during inference, `--gpu-share`,
`--auto-yield`, `--power quiet|auto|guarded` and `--background-model`
(priority classes) lower the GPU duty cycle without changing output tokens.
`--idle-unload-secs` frees memory when idle. On Unix, SIGHUP reloads the
the profile's hot keys and model list, even under `nohup`. With `--models-file`,
SIGHUP reads the model list from that file, even without a profile. With
neither source, SIGHUP drains connections and exits unless the launcher
ignored the signal. SIGUSR2 hands the socket to a new binary without downtime
unless the [SSD prefix cache](serve-prefix-ssd.md) is active. In that
case the server keeps serving and upgrades require a restart.
See [configuration](design/configuration.md) for details.
