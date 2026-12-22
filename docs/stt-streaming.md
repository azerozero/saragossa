# Streaming STT in `saragossa serve`

Three uses share the same Whisper model, loaded with `--stt-model`.

## Full file: `POST /v1/audio/transcriptions`

OpenAI-compatible `multipart/form-data` request: `file` (WAV), `language`
(`auto` by default), `response_format`, `stream`, `timestamp_granularities[]`.

| `response_format` | Decoding | Response |
|---|---|---|
| `json` (default) | `<\|notimestamps\|>` | `{"text": …}` |
| `text` | `<\|notimestamps\|>` | plain text |
| `verbose_json` | `<\|t.tt\|>` tokens | `text`, `language`, `duration`, `segments[]` |
| `srt`, `vtt` | `<\|t.tt\|>` tokens | SRT or WebVTT subtitles, one block per segment |

Any other `response_format` answers 400. `srt` and `vtt` do not accept
`stream`.

Each segment carries `id`, `seek`, `start`, `end`, `text`, `tokens`,
`temperature` (always 0), `avg_logprob`, `compression_ratio` and
`no_speech_prob`. The timestamp rules are OpenAI's (first timestamp ≤ 1 s,
increasing pairs, timestamp mass against the best text token). `avg_logprob`,
`compression_ratio` (zlib) and `no_speech_prob` are computed per 30 s window,
as in `whisper`.
In `auto`, `language` is the ISO code detected after `<|startoftranscript|>`.

`timestamp_granularities[]=segment` requires `verbose_json`. `word` answers
501: word-level alignment would need a DTW over the cross-attention heads.
Timestamped mode decodes a different token sequence: its text can differ
slightly from `json`.

Long audio follows the existing split into windows of at most 30 s, cut at
the energy minimum between 29 and 30 s.

### Streamed output: `stream=true`

`text/event-stream` response, in the format of OpenAI's recent transcription
models:

```text
data: {"type":"transcript.text.delta","delta":"Bonjour"}

data: {"type":"transcript.text.delta","delta":" à tous."}

data: {"type":"transcript.text.done","text":"Bonjour à tous."}
```

A delta is sent as soon as a token completes visible text. Trailing
whitespace and an incomplete UTF-8 character wait for the next token. The
concatenation of the deltas equals `text`, which equals the `json` response.
`verbose_json` does not accept `stream`. An error after the headers produces
a `{"type":"error",…}` event, then the connection closes.

## Translation to English: `POST /v1/audio/translations`

Same multipart, same audio formats and same `response_format` values as
transcription, on the same real-time audio lane and under the same memory
guard. The Whisper prefix carries `<|translate|>` instead of
`<|transcribe|>`: the returned text is in English. As with OpenAI, there is
no target language; a `language` field is ignored. The source language is
detected on the logits that follow `<|startoftranscript|>` (one decoder step
per 30 s window), then placed in the prefix, because `<|translate|>` without
a language token clearly degrades the output; `verbose_json` returns it in
`language`.
`stream=true` answers 400.
An English-only model (`*.en`, without `<|translate|>`) answers 400
(`param: "model"`) with an explicit message. Whisper large-v3-turbo was not
trained for translation: prefer `small`, `medium` or `large-v3`.

```sh
curl --unix-socket /tmp/saragossa-serve.sock http://localhost/v1/audio/translations \
  -F file=@interview.mp3 -F response_format=srt
```

## Streamed input: `POST /v1/audio/transcriptions/stream`

The STT route reads `Content-Length` bodies before handing off to the
sequential engine thread: it does not read chunked requests and does not
answer while the request is still being received (DFN3 denoising has its own
duplex transport). Streamed input therefore goes through a session: one
request per audio chunk, one JSON response per request. The client stays
blocking and simple, like reti's HTTP client.

- Body: raw s16le mono 16 kHz PCM (same format as the output of
  `/v1/audio/speech` with `stream: true`). An empty body is allowed.
- `X-Saragossa-STT-Session`: when absent, the server opens a session;
  otherwise, the identifier returned by the first response.
- `X-Saragossa-STT-Language`: language, read at open time (`auto` by
  default).
- `X-Saragossa-STT-Final: true`: last chunk, closes the session.

An intermediate response separates stable words from the current hypothesis.

```json
{"session":"stt-34e67041a38c637eb1f820f2eb9b4590","final":false,"committed":"Le romantisme présentait","partial":"un important","audio_seconds":2.5}
```

The final response includes the full transcript in `text` and closes the session.

```json
{"session":"stt-34e67041a38c637eb1f820f2eb9b4590","final":true,"committed":"…","partial":"","text":"…","audio_seconds":9.4}
```

### Stabilization

Each chunk re-runs the transcription of the current window (≤ 30 s). The
model and its GPU weights stay resident; the encoder runs again over the whole
window, because Whisper has no causal encoder and always pads to 30 s: the
cost of a chunk barely depends on its size. The words shared by the last two
hypotheses become `committed` (LocalAgreement-2, as in whisper_streaming). A
hypothesis that contradicts the agreement removes nothing from `committed`,
and `partial` holds the rest of the last hypothesis.

The window closes as soon as 30 s + 10 ms have been received: at that point,
the batch cut at the energy minimum is known without any later audio. Its text
is transcribed once and replaces that window's local agreement in
`committed`. Likewise, the final text is authoritative over the open window:
`committed` is a stabilized preview, not a promise. The measurement test
counts the stabilized words revised this way. The final text is therefore
exactly the batch text on the same PCM. After the last chunk, only the open
window is left to decode; if no audio has arrived since the last hypothesis,
it is reused without any new computation.

### Limits

Admission refusals answer 400 before any inference and leave the session
intact.

- Chunk of at most 30 s (960,000 bytes), refused before copying.
- At most 30 min of audio, 18,000 chunks and 7,328 inferences per session.
- An empty chunk, or one that does not add 250 ms of audio since the last
  hypothesis, returns the last state without inference.
- The window keeps at most two windows of capacity (60 s of f32, 3.8 MB)
  after each close; the text of closed windows is bounded by the maximum
  duration.
- At most 8 sessions; opening the ninth evicts the least recently used one.
  A session idle for 5 min is closed.
- An inference error aborts the session: the client opens a new one. A failed
  response write (client gone) keeps it, already advanced.
- Session identifiers contain 128 random bits. Keep them private and reuse
  the exact value returned by the server.
- Identity with the batch holds for the same PCM: a client that quantizes to
  s16 must compare against the batch of the s16 WAV, as reti does.
- The client sets the pace: one send every 0.5 to 1 s is fine.

## Tests and measurements

The CPU tests cover the timestamp rules, segments, deltas, LocalAgreement,
window cuts and the SSE format. On real weights:

```text
SARAGOSSA_WHISPER_DIR=<snapshot> SARAGOSSA_FLEURS_DIR=<fleurs-wer-v1> \
  cargo test --release --test stt_streaming -- --ignored --nocapture --test-threads=1
```

`fleurs_stream_latency_and_wer_report` simulates a real-time client (virtual
audio clock, measured processing) and prints the latencies and the WER.
