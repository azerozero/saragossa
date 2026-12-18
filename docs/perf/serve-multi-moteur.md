# Multi-engine serve (`--engines N`)

A single `saragossa serve --engines N` loads the LLM, Whisper, the TTS and
diarization once, then runs N engines in parallel, each with its own KV, its
own Metal scratch and its own block prefix cache.

## Measurement (M5 Max 128 GB, 25 Nov 2026)

Voice bench: N chains diarization → STT → streamed LLM → streamed TTS, 12 turns
per chain, `temperature 0`. Models: Qwen3.6-35B-A3B-4bit (MTP, mmap weights),
whisper-large-v3-turbo, Qwen3-TTS-12Hz-1.7B-CustomVoice-6bit and
Nemotron-3-Diarization. Prefix cache off, quiet gate loadavg < 2,
on mains power, GPU lock. Footprint = `footprint` of the serve process (rounded
to the GB); system memory = anonymous + wired + compressed (`vm_stat`).

| N | warm / peak footprint | peak system memory | first_sound p50/p95 | tts_rtf p50/p95 | decode tok/s per chain |
|---|---|---|---|---|---|
| 1 (before) | 11 / 12 GB | 65.0 GB | 1.48 / 1.58 s | 0.218 / 0.241 | 124 |
| 1 | 11 / 12 GB | 65.0 GB | 1.45 / 1.61 s | 0.215 / 0.242 | 126 |
| 2 | 12 / 12 GB | 65.9 GB | 2.01 / 2.30 s | 0.326 / 0.372 | 87 |
| 3 | 12 / 13 GB | 67.2 GB | 2.77 / 3.13 s | 0.435 / 0.493 | 60 |
| 4 | 12 / 13 GB | 67.4 GB | 3.52 / 3.87 s | 0.587 / 0.642 | 46 |
| 6 | 13 / 15 GB | 68.8 GB | 5.26 / 5.57 s | 0.854 / 0.949 | 32 |

"Before": binary of PR #352 (bb61467, without `--engines`); "1" to "6":
binary 47b417f of this branch with `--engines N`, same session, same
environment (`SARAGOSSA_RUST_PREFIX_CACHE=0`, `SARAGOSSA_RUST_MMAP_WEIGHTS=1`,
official MTP sidecar), FLEURS fr clips 0, 1, 2, 4 repeated, TTS seed 7.
Each chain records per turn the transcription, the response and the SHA-256
of the received PCM. Identity: at every turn,
transcription, response and PCM hash are identical between N=1 and the old
binary, and between each N and N=1. At N=6, a playback gap of 0.36 s appears
(p95 `tts_rtf` 0.95).

## Old setup: one serve per chain

Same bench, one process per chain (24 Nov, binary prior to PR #352,
system memory): about +16 GB per chain (62.8 → 78.9 → 94.7 GB, cut-off at
110 GB from N=4); first_sound p50 1.70 s at N=3 and 2.14 s at N=4.

## Reading

- Memory: about +0.5 GB per additional chain, against ~16 GB.
- Latency: multi-engine is slower than the old setup at the same N
  (2.77 s against 1.70 s at N=3). Cumulative decode throughput only goes from
  125 to ~190 tok/s: the Metal command queue of the prefill, Whisper,
  diarization and the TTS codec is shared between engines (the decode arenas
  already have their own). The 27 Nov ablation (below) points instead to a GPU
  shared in time, dominated by the TTS.
- With N > 1 the decoder's internal prefix cache, the TTS prefill memo and
  batches are disabled. Streamed STT is serialized across engines. Engines
  can share the [opt-in SSD store](../serve-prefix-ssd.md) and its single
  writer under the same memory guard.

## Ablation at N=6 (27 Nov 2026)

Same machine, same models and same environment, binary of `main` (862f917).
The per-chain throughput in the table above is an active decode: it does not
measure the global throughput. Here, each chain does the same fixed work (8
turns, FLEURS fr clips 0, 1, 2, 4 in rotation shifted by one step per chain,
so that arrivals are not synchronous). Global throughput is LLM tokens (or
audio seconds) emitted by all chains, divided by the wall time between the
common start and the end of the last turn. The intra-request gap is computed
per received HTTP chunk, with a simulated continuous playback.

Three cells:

- full: diarization, STT, LLM and TTS;
- LLM only: same transcription, without TTS;
- TTS only: the same clauses as the full run.

The loadavg < 2 gate and mains power are checked on every pass. The full cell
has 4 passes, the other two 3.

| Cell | duration (s) | global LLM tokens / s | global audio (× real time) | active decode p50 per chain | first_sound p50 |
|---|---|---|---|---|---|
| full | 113.5 to 115.6 (avg. 114.3) | 22.7 to 23.2 | 7.81 to 7.95 | 39 to 44 tok/s | 3.86 to 3.94 s |
| LLM only | 16.9 to 17.0 | 154.5 to 155.7 | — | 29.3 to 29.5 tok/s | — |
| TTS only | 97.3 to 98.1 | — | 9.20 to 9.27 | — | 1.20 to 1.26 s |

- The times add up: LLM only + TTS only = 114.7 s, against 114.3 s for the
  full run. This is compatible with the GPU being shared in time with no useful
  overlap, without proving it. Under this serialization hypothesis, the TTS
  takes about 85% of the time and the LLM 15%, and a perfect row-wise LLM
  (s → ∞) would cap the global throughput at about ×1.17.
- No intra-request gap over 48 turns per pass. The cumulative playback wait
  stays under 1 s per full pass.
- Identity: response and PCM SHA-256 identical per clip to the reference pass,
  for all passes and cells (TTS only reproduces the PCM of the full run).

### Cost of the TTS u6 matmuls in rows

Bench `tts_u6_rows_cost_bench` (`--ignored --release`): synthetic weights with
the shapes of the talker (28 layers, 1.15 GB) and of the code predictor (5
layers, 64 MB). It measures the GPU duration of a command buffer, as a median
of 7, over 3 runs.

| R streams | talker: row-wise qmv (default) | R × mono qmv | `QmmBatchedU6` | predictor: rows | `QmmBatchedU6` |
|---|---|---|---|---|---|
| 1 | 2.63 to 2.71 ms | — | — | 0.196 to 0.201 ms | — |
| 2 | 3.00 ms (×1.1) | 4.39 ms | 16.4 ms | 0.22 ms (×1.1) | 1.06 ms |
| 4 | 5.39 ms (×2.0) | 7.87 ms | 18.4 ms | 0.42 ms (×2.1) | 1.32 ms |
| 6 | 7.40 to 7.45 ms (×2.8) | 11.33 ms | 22.0 ms | 0.55 ms (×2.8) | 1.62 ms |

- The row-wise qmv (bit-exact against the mono one from R ≥ 3) does 6 streams
  in 2.8 × T(1), that is s ≈ 2.1 against 6 × T(1); against the 6 measured mono
  qmv (11.33 ms), the gain is ×1.52. `QmmBatchedU6` is 3 times
  slower than it at R = 6 and is not suitable.

#### Revised reference: R full passes on R queues (28 Nov 2026)

The "R × mono qmv" above rereads each weight R times in a row, so it is warm in
cache. The serve does R full passes, one per engine, on distinct queues and
distinct outputs. The bench measures this case and the row-wise qmv with the
same clock (wall time, from the commit to the end of the last command buffer),
over 3 runs (loadavg < 2 gate, mains power):

| R | talker: R queues | talker: rows | ratio | predictor: R queues | predictor: rows | ratio |
|---|---|---|---|---|---|---|
| 2 | 3.47 to 3.50 ms | 3.31 to 3.33 ms | 1.05 | 0.51 to 0.55 ms | 0.38 ms | 1.33 to 1.46 |
| 4 | 6.58 to 6.66 ms | 5.70 to 5.71 ms | 1.15 to 1.17 | 0.81 to 0.82 ms | 0.58 to 0.62 ms | 1.32 to 1.42 |
| 6 | 9.71 to 9.88 ms | 7.73 to 7.74 ms | 1.26 to 1.28 | 1.16 to 1.18 ms | 0.75 to 0.76 ms | 1.52 to 1.57 |

- Concurrent queues already overlap: 6 talker passes take 9.7 to 9.9 ms of
  wall time, against 16.0 ms in sequence (GPU duration). The gain of rows over
  the current scheme shrinks to ×1.27 (talker) and ×1.55 (predictor) at R = 6.
- Frame profile at N=1, codec not overlapped (`SARAGOSSA_TTS_CODEC_OVERLAP=0`,
  `SARAGOSSA_TTS_INTERNAL_PROFILE=1`, `SARAGOSSA_RUST_DECODE_PROFILE=1`,
  sampled CustomVoice, 118 frames, 2 passes), GPU duration per frame:
  talker 3.37 to 3.40 ms, fused CP frame 5.15 to 5.18 ms (891 dispatches),
  codec 2.10 ms. The default overlap mixes the codec's GPU work with the other
  phases. There is therefore no clean GPU measurement at N=6, and no end-to-end
  bound is retained here.

## Priority classes (`--background-model`, 29 Nov 2026)

`--background-model ID` (`serve.background_models`) classes a chat model as
"background". The other GPU requests are "real time": audio routes, and chat to
another model. As long as a real-time request is running, the thread serving
the background sleeps after each command buffer, as under `--gpu-share`, at
`--background-share` (`serve.background_share`, 10% by default). The share
retained is the minimum with the global share, automatic yielding included. As
soon as the last real-time request ends, the background is woken up. The
kill-switch is `SARAGOSSA_SERVE_PRIORITY=0`. Without a background model,
nothing changes.

Measurement: `--engines 2`, background = Qwen3.8-27B-4bit (MTP), generating a
long text in greedy mode. Real time = streamed Qwen3-TTS-12Hz-1.7B-CustomVoice-6bit
TTS, seed 7, with the time to the first PCM chunk. ABBA/BAAB blocks, priority
off (A) or on (B) by restarting the serve, 2 blocks, 3 requests per cell:
n = 12 per condition. The start waits for a loadavg < 2 and mains power; within
the block, loadavg ranged from 1.9 to 3.7.

| Condition | first sound p50 (min-max) | full TTS p50 | background during TTS | background outside TTS |
|---|---|---|---|---|
| alone (no background) | 0.152 s | — | — | — |
| background, priority off | 0.282 s (0.255-0.348) | 2.46 s | 39.5 to 41.4 tok/s | 43 to 45 tok/s |
| background, priority on | 0.175 s (0.169-0.191) | 0.90 s | 1.9 to 3.3 tok/s | 43 to 44 tok/s |

B/A ratio of the mean first sound: 0.59 and 0.62 depending on the block. The
background resumes its throughput as soon as the real-time request ends.
