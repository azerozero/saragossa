# Qwen3-TTS memory

The talker receives projected embeddings, never text identifiers. Its generic
embedding field is therefore not used for synthesis, but the Metal arena was
uploading it anyway. For a `[151936, 2048]` table, this kept two unused copies
of 1 244 659 712 bytes each: CPU and GPU. A one-row table replaces this field;
the text table actually used stays intact.

The codec no longer loads `encoder.*`. Encoding of cloning references belongs
to the separate Mimi loader. After a successful upload, the CPU weights of the
vocoder are freed. Those of the prefix are freed too if its GPU path is
active. The RVQ codebooks used on CPU remain present. The first CPU access to
a freed weight rereads it from the local snapshot and checks its SHA-256
before memoizing it. A modification of the file causes an explicit error.
Without a GPU codec, the CPU weights stay loaded. The greedy path reloads its
historical CPU prefix; no floating-point computation or kernel is replaced.

## Kill-switches

Each option is active by default and is decided when the model is loaded.

| Variable set to `0` | Behavior restored |
|---|---|
| `SARAGOSSA_TTS_COMPACT_TALKER_EMBEDDING` | CPU and GPU copies of the vocabulary in the talker |
| `SARAGOSSA_TTS_CODEC_DECODER_ONLY` | Loading of the encoder weights in the codec |
| `SARAGOSSA_TTS_CODEC_LAZY_CPU` | Keeping the CPU weights after the Metal upload |

## Readings and parity

`SARAGOSSA_TTS_MEMORY_PROFILE=1` logs once each phase of loading, prefill,
arena creation and first PCM. `metal_allocated` comes from
`currentAllocatedSize`. The weight caches, concatenations and scratch use
`allocatedSize`, with deduplication of the handles in each executor. The
quantized weights already shared are not all in the upload cache: do not
equate its sum with the Metal total. The arenas report their persistent
allocations and their scratch separately; the CPU KV are counted apart. The
`codec_stream` phase counts the codec's temporary pool, its convolution
contexts and its KV separately with `allocatedSize`.

`SARAGOSSA_TTS_MEMORY_PROBE=1` adds `footprint` to each phase. This mode
disturbs the timings: disable it for latency series. The server embedder is
lazy and is not loaded by a synthesis request alone.

The `tts_pcm_digest` example accepts a local snapshot, a voice (or `-` for
VoiceDesign) and a JSON corpus mapping names to texts. It emits the SHA-256 of
the **f32 little-endian PCM before HTTP conversion**, in greedy and in sampled
mode with seed 0. Two texts on Serena, Ryan and VoiceDesign give 12 SHAs.
Compare the outputs with the three kill-switches at `0`, then with their
default values. The ignored tests also cover the CPU/Metal references.

For performance, start a fresh server per series, warm up with a short text
then the first text, and measure five repetitions of the two texts in ABBA
order. `time -l` also covers loading. Acquire the GPU lock and check
`python3 -I -c "import os,sys; sys.exit(0 if os.getloadavg()[0]<2 else 1)"`
before each series, including after acquiring the lock. Keep peak RSS, peak
footprint, RTF and TTFA separate; the Metal bytes are part of the unified
memory of the process and do not add to the footprint.

## Measured reference

Reference `3db0afc`, M5 Max (18 cores, 128 GiB), macOS 26.5.1. A fresh
`serve` process reproduces 7 613 700 072 bytes of peak footprint, without
probes. The detailed reading below covers Serena, C400, seed 0, at first PCM;
the probes are enabled in a separate process. The CPU values of the tables
come from their capacities and the GPU values from the Metal counters.

| Item before optimization | Decimal MB | Note |
|---|---:|---|
| CPU text table used | 1 244.7 | Kept for the text projections |
| Copy of this table in the talker, CPU | 1 244.7 | Never read by TTS generation |
| Copy of this table in the talker, GPU | 1 244.7 | Upload of the generic arena |
| Talker, CPU-side layer representation and head | 1 239.1 | Weight inventory after conversion; overlaps the shared storage |
| Talker, quantized weight upload | 1 151.9 | Metal delta at load; storage already shared |
| Code predictor, initial upload | 65.6 | Metal delta; extra tables and heads below |
| Code predictor, CPU-side layers and projection | 70.7 | Inventory after conversion |
| Code predictor, CPU-side heads | 27.5 | Inventory after conversion |
| Embeddings of the 15 codebooks, CPU | 251.7 | Used by the reference path |
| Code embedding and text projection, CPU | 32.5 | Tables actually used |
| GPU cache of the active code predictor | 144.8 | Includes tables and heads; excludes initial upload |
| Concatenated QKV of the code predictor | 17.0 | No talker concat in this path |
| CPU codec | 681.8 | Includes the audio encoder unused by synthesis |
| GPU codec at load | 422.6 | Metal delta |
| CPU talker KV | 58.7 | Prefill cache, distinct from the GPU reserve |
| GPU talker KV | 184.4 | Reserve bounded by the prompt and the server cap |
| GPU code predictor KV | 0.8 | Short sequence, reset between frames |
| Persistent arenas excluding KV | 0.10 | Talker and code predictor |
| Arena and backend scratch | 1.11 | After the first frame, excluding the codec pool |
| First f32 PCM chunk | 0.031 | Four frames; excludes the response accumulation |
| Tokenizer | 66.1 | Footprint delta of the BPE load |
| Server text embedder | 0 | No call to the embeddings endpoint |

These items do not add up to the footprint: unified weights are accessible
from CPU and GPU, and the driver and the allocator have their own footprint.
At first PCM, `footprint` attributes 3 721.3 MB to `MALLOC_LARGE`, 452.5 MB to
`MALLOC_SMALL`, 3 259.3 MB to `IOAccelerator` and 125.8 MB to unmapped
graphics, for 7 569.9 MB physical. The uninstrumented peak is authoritative
for the ABBA. The accumulated PCM content is bounded to 6.144 MB at the cap of
800 frames; the capacity of the `Vec` may be larger because of its geometric
growth. The PCM channel may hold pending chunks, within the same content
bound, and the codes amount to at most 51.2 kB excluding vector metadata. The
arenas and the QKV stay unchanged: their cost does not justify changing the
compute path to fix the two vocabulary copies totaling 2 489.3 MB.

## ABBA comparison of 17 November 2026

Before: `3db0afc`; after: `f68a29f`, before the merge of main. Each series
uses a fresh server under `time -l`, two warm-ups then five repetitions of
each of the texts `bench140` and `c400`. For each voice and each mode, the
order is A1, B1, B2, A2: ten measurements per text and per version. Timings
are measured after warm-up; the peaks include loading. The retained peak is
the maximum of the two processes of each version. The GB are decimal. RSS and
footprint remain two distinct measures.

| Mode / voice / text | Peak footprint A / B (GB) | Peak RSS A / B (GB) | Median RTF A / B | Median TTFA A / B (ms) | p95 TTFA A / B (ms) |
|---|---:|---:|---:|---:|---:|
| Greedy / Ryan / bench140 | 7.470 / 4.668 | 7.138 / 4.390 | 1.0837 / 1.0471 | 904.7 / 891.8 | 951.2 / 934.8 |
| Greedy / Ryan / c400 | 7.470 / 4.668 | 7.138 / 4.390 | 1.1389 / 1.1468 | 1331.2 / 1331.7 | 1441.5 / 1493.4 |
| Greedy / Serena / bench140 | 7.496 / 4.636 | 7.165 / 4.323 | 1.0899 / 1.0970 | 900.5 / 911.5 | 978.2 / 981.0 |
| Greedy / Serena / c400 | 7.496 / 4.636 | 7.165 / 4.323 | 1.3659 / 1.3723 | 1342.7 / 1359.1 | 1926.0 / 1437.4 |
| Greedy / VoiceDesign / bench140 | 7.498 / 4.649 | 7.166 / 4.340 | 1.1639 / 1.1661 | 1620.1 / 1629.0 | 1666.5 / 1659.2 |
| Greedy / VoiceDesign / c400 | 7.498 / 4.649 | 7.166 / 4.340 | 1.1693 / 1.1830 | 2049.5 / 2053.2 | 2456.8 / 2137.8 |
| Sampled / Ryan / bench140 | 7.649 / 4.844 | 7.266 / 4.468 | 0.1896 / 0.1894 | 437.3 / 434.0 | 454.1 / 444.5 |
| Sampled / Ryan / c400 | 7.649 / 4.844 | 7.266 / 4.468 | 0.1691 / 0.1698 | 879.3 / 897.7 | 897.8 / 915.0 |
| Sampled / Serena / bench140 | 7.629 / 4.843 | 7.246 / 4.461 | 0.1793 / 0.1798 | 438.8 / 442.5 | 445.1 / 452.1 |
| Sampled / Serena / c400 | 7.629 / 4.843 | 7.246 / 4.461 | 0.1641 / 0.1649 | 894.2 / 919.0 | 910.8 / 943.4 |
| Sampled / VoiceDesign / bench140 | 7.688 / 4.849 | 7.304 / 4.472 | 0.2565 / 0.2671 | 1054.0 / 1151.4 | 1135.6 / 1298.1 |
| Sampled / VoiceDesign / c400 | 7.688 / 4.849 | 7.304 / 4.472 | 0.2044 / 0.2103 | 1651.0 / 1791.8 | 1685.1 / 1941.9 |

Peak footprint drops by 36.5 to 38.2 %. Median RTF changes range from −3.4 to
+4.2 %. Sampled VoiceDesign shows a median TTFA increase of 9.2 % on the short
text and 8.5 % on the long text; its RTF rises by 4.2 % and 2.9 %
respectively. This reading establishes the memory gain and does not allow
claiming a latency gain or concluding on the cause of the differences.

### Load at the start of the series

The 24 series passed the `load1 < 2` gate before and after acquiring the GPU
lock, with priority 5 and `taskpolicy -b`. Four attempts were refused under
the lock and requeued before any measurement. The one-minute load read right
after the gate ranges from 0.958 to 1.998.

| Mode / voice | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Sampled / Serena | 0.958 | 1.400 | 1.382 | 1.059 |
| Sampled / Ryan | 1.377 | 1.255 | 1.201 | 1.262 |
| Sampled / VoiceDesign | 1.871 | 1.174 | 1.712 | 1.552 |
| Greedy / Serena | 1.679 | 1.619 | 1.467 | 1.941 |
| Greedy / Ryan | 1.554 | 1.998 | 1.693 | 1.860 |
| Greedy / VoiceDesign | 1.858 | 1.814 | 1.811 | 1.591 |

### Identity and checks

The 12 SHAs of the f32 PCM are identical with the optimizations active and
with the three kill-switches at `0`, as well as against main `c6b2336`. The
three isolated ablations on Serena each give four identical SHAs. The 12 HTTP
groups each kept the same fingerprint and the same byte count across the
twenty A/B responses measured.

The ignored test `tts_prefill_memo_metal_codes_identical_multiple_voices`
passes with `SARAGOSSA_QWEN3_TTS_VOICEDESIGN_DIR` set to the local snapshot.
After merging main `a755f50` into `69239d5`, formatting, strict Clippy, the
build and `cargo test --release --all-features` succeed: 1 372 tests pass,
with no failures. The 12 SHAs after the merge are identical to main
`a755f50` rebuilt separately, with the optimizations both active and disabled.
The comparison against main was therefore refreshed after it moved on during
the measurements.
