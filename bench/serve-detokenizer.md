# Stop detection and incremental decoding in the server

## Contract and qualification

The server uses `tokenizers` 0.22.2 `DecodeStream` only if the decoder is
**pure ByteLevel**. Normalizers and pre-tokenizers do not take part in
decoding. Decoder sequences, Metaspace, cleanup and Gemma are not qualified.
Gemma 4 keeps its five control markers, whose ids are resolved once when the
stream is created.

ByteLevel turns each token surface into bytes, concatenates them and applies
`from_utf8_lossy`. As soon as a delta does not end with U+FFFD, its final
boundary holds no incomplete UTF-8 byte: later bytes can no longer change its
text. `DecodeStream` keeps the context of that join. Ignored special tokens and
missing ids produce no bytes and are dropped before the window. With
`skip_special_tokens=false` the special tokens are kept; the tests check both
modes.

The ids since the last stable delta form a second window, used for the tail
snapshot. It makes it possible to detect a stop **at the same token** as full
decoding, even if the token contains `STOP` followed by an incomplete UTF-8
byte. A literal U+FFFD is held back as cautiously as a UTF-8 fragment. The
final snapshot, already fully decoded by `finish_completion`, releases the tail
and checks the emitted prefix once.

In release builds, the stream keeps the decoded text in a buffer and an emitted
length, with no copy and no prefix comparison on each qualified token. A new
stop starts in the new bytes or in the last `L-1` bytes of the previous
snapshot, where `L` is the maximum stop length. The search keeps `L+3` bytes,
rounded down to the previous UTF-8 boundary: the margin covers the replacement
of the last U+FFFD. The empty think block is always filtered before the stops.
Holding back a stop prefix examines suffixes only.

An unqualified configuration, a `DecodeStream` error or a tail of more than 64
tokens uses full decoding. The latter compares the emitted prefix. A degraded
ByteLevel stream resumes with a fresh `DecodeStream` as soon as the full
snapshot no longer ends with U+FFFD: that boundary holds no incomplete UTF-8
byte. The resume step still searches for stops in the whole snapshot. The
fallback stays quadratic while this boundary is missing, and for unqualified
decoders. The `fallback_decodes` counter is logged on drop only if a qualified
stream degraded, including for `TextStop` and batch streams. A run of ignored
special tokens does not grow the window. No Gemma performance gain is claimed.

## CPU oracles

The `serve::streaming` tests cover:

- UTF-8 across several tokens, invalid bytes, literal U+FFFD, leading spaces,
  unknown ids, kept/ignored special tokens and long runs of special tokens;
- concatenated deltas and tail equal to full decoding at every cut;
- `finish()` at every cut, including inside the empty think block;
- stops at the start, spanning several tokens, multibyte, nested and present
  before an incomplete UTF-8 byte in the same token;
- two properties of 256 cases each on random bytes and stops;
- the 42 `ids`/`ids_special` sequences of the local goldens of each of the
  three families Qwen, Gemma 3 and Gemma 4, at every cut, plus 128 random
  sequences per family; tokenizer SHA-256 checked before use.

The test `bytelevel_batch_preserves_content_stop_position_and_usage` also
checks two interleaved streams without a GPU: content, `stop` finish, number
of tokens consumed and no extra consumption after the stop. The streaming
oracles also compare each decision with that of `TextStop`.

Missing local fixtures are reported as `SKIP`. Explicitly setting
`SARAGOSSA_TOKENIZER_QWEN3`, `SARAGOSSA_TOKENIZER_GEMMA3` and
`SARAGOSSA_TOKENIZER_GEMMA4` forces their validation and makes the test fail if
the file is missing or its SHA differs. Weight files are not read.

```sh
cargo test --no-default-features --features devtools --bin saragossa serve::
cargo test --no-default-features --lib tokenizer::
cargo test --release --no-default-features --features devtools \
  --bin saragossa detokenizer_cpu_bench -- --ignored --nocapture
```

## Measurement of 14 November 2026

Parent: `057a7bf`. Local Qwen tokenizer matching the `qwen3.jsonl` golden,
SHA-256 `06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523`.
CPU release build without the Metal feature. The harness contains the parent
path (full decoding, contains/find, suffix and copy of the emitted text) and the
candidate serve path, in the same binary. No GPU, network or model weights.

Fixed multilingual corpus, repeated, two absent stops. One warm-up pair
discarded, then nine pairs, before/after order alternated. Monotonic timing of
the CPU work; median in ms/token. At 1k/8k/32k, the 128 steps following N
tokens are measured, setup excluded. At 200 tokens, the whole response without
setup. The candidate checks the snapshot against the oracle and zero fallbacks
outside the timer.

| Tokens already produced | Parent ms/token | Incremental ms/token | Incremental min-max |
|---:|---:|---:|---:|
| 200 (whole response) | 0.005843 | 0.000674 | 0.000669-0.000685 |
| 1,024 | 0.058551 | 0.000690 | 0.000664-0.000707 |
| 8,192 | 0.432236 | 0.000663 | 0.000629-0.000699 |
| 32,768 | 1.792081 | 0.000686 | 0.000646-0.000789 |

The slope tied to response length disappears on this corpus; the cost at 32k
stays well below the 0.5 ms/token threshold. These values are not directly
comparable with the 0.21/1.67/6.5 ms of the initial audit, whose corpus and
harness differ. No server throughput or GPU inter-token gain is inferred from
this CPU measurement; the 8k/32k service protocol remains to be run under the
GPU lock.
