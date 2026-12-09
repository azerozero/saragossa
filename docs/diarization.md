# Diarization: nvidia/Nemotron-3-Diarization

`saragossa diarize` and `POST /v1/audio/diarization` answer "who speaks
when" on a recording, up to 8 speakers, offline.

## License and notices

The `nvidia/Nemotron-3-Diarization` weights are published by NVIDIA under
**OpenMDW-1.1** (<https://openmdw.ai/license/1-1/>): commercial or non-commercial
use, modification and redistribution without restriction, no constraint on the
outputs. The license and its notices must accompany any redistribution of the
weights; saragossa ships none and does not download them. The license's
termination clause applies in case of an infringement action against the
model. The reference code followed is that of 🤗 Transformers 5.22
(Apache-2.0); no file from it is copied into this repository.

## Usage

```bash
saragossa diarize --model-dir /path/Nemotron-3-Diarization audio.wav            # RTTM
saragossa diarize --model-dir /path/Nemotron-3-Diarization --format json a.wav  # JSON
saragossa serve --diar-model /path/Nemotron-3-Diarization ...
curl --unix-socket /tmp/saragossa-serve.sock -F file=@a.wav [-F response_format=rttm] \
     http://localhost/v1/audio/diarization
```

Files read: `config.json` and `model.safetensors`. The WAV is downmixed to mono
and resampled to 16 kHz (same reader as the STT, 500 s at most). The JSON
response is `{"duration": s, "segments": [{"speaker", "start", "end"}]}`,
in seconds; speakers are numbered in order of arrival. Rust API:
`saragossa::diarization::DiarizationModel::{from_model_dir, diarize,
speaker_probabilities}`.

## Specification

Source: `config.json`, `processor_config.json`, the `model_config.yaml` of the
`.nemo`, and the 🤗 Transformers 5.22 code
(`modeling_nemotron3_diarization.py`, `processing_nemotron3_diarization.py`,
`feature_extraction_nemotron_asr_streaming.py`).

| Stage | Detail |
|---|---|
| Input | mono 16 kHz, f32 |
| Front-end | pre-emphasis 0.97; 512-point STFT, hop 160 (10 ms), symmetric Hann window of 400 centered in 512, `center=True` with zero padding; power; 128-band Slaney mel bank 0-8 kHz (librosa, Slaney norm); `ln(x + 2^-24)`; **no normalization**; `floor(L/160)` valid frames, the final centering frame is masked to 0. No dither at inference. |
| Subsampling | **no conv2D**: `feature_stacking` ×8, 8 frames of 128 bands concatenated (zeros for the last group) then `Linear 1024 → 512` without bias. Encoder frame = 80 ms. |
| Offline chunking | chunks of 340 frames (27.2 s) + 40 lookahead frames, no look-back. Each chunk is preceded by the speaker cache (≤ 264 frames) and the FIFO (≤ 40). RoPE positions reset to 0 for each chunk. |
| Encoder | input LayerNorm; 31 pre-norm layers: `x + o(attn(LN1 x))`, `x + fc2(GELU(fc1(LN2 x)))`; d = 512, 8 heads of 64, bidirectional MHA (no GQA), q/k/v without bias, o with bias; rotate-half RoPE over the whole head, θ = 10⁴; FFN 2048, exact GELU (erf); final LayerNorm; eps 1e-5. 99.2 M parameters. |
| Head | `Linear 512 → 192`; sub-pixel conv1d `192 → 1536`, k = 3, padding 1, reshaped to `[T, 8, 192]` → `[8T, 192]` (back to 10 ms); `ReLU → Linear 192 → 192 → ReLU → Linear 192 → 8`; sigmoid = per-speaker activity. |
| Cache (AOSC) | after each chunk, the chunk's frames enter the FIFO; if it exceeds 40, at least 300 frames move to the cache; beyond 264 frames, compression by score `ln p − ln(1−p) + Σ ln(1−p) − ln ½` (bounds 0.25), bonus 0.05 for recent frames, strong bonus (+2 ln 2) for the best 24 and weak bonus (+ln 2) for the best 48 per speaker, 1 learned silence slot per speaker, 33 slots per speaker. |
| Post-processing | `p > 0.5` per speaker and per 10 ms frame; segments = runs of active frames; **no merging, minimum duration or margin**; overlaps kept; 8 speakers at most. |

Streaming (chunks of 3 to 9 frames, FIFO 264) reuses the same cache with
other sizes; it is not exposed here.

## Execution in saragossa

- Front-end, stacking, cache and thresholding: CPU (rayon for the mel).
- 31 layers: Whisper's resident encoder, one command buffer per chunk,
  f32 GEMM, with a `rope_heads_inplace_f32` kernel applied to q and k. Whisper's
  bf16 GEMM path is not enabled for diarization.
- Projection, conv1d (im2col + GEMM) and head: `Linear` (per-op Metal GEMM).
- The last encoder frame, when it only contains the masked centering frame,
  stays a query (the head's conv1d reads its neighbor) but leaves the keys:
  Steel d64 with reduced `kL`, or truncated K/V on CPU.
- Without Metal (`--cpu`), the CPU oracle does the same computation.

## Measurements (M5 Max, 16 Nov 2026)

Reference: f32 CPU torch reimplementation of the 🤗 5.22 code (the installed
transformers 5.8.1 does not know this model), on 5 concatenated FLEURS EN clips
(46.6 s), 5 FLEURS FR clips (45.4 s) and the 8-voice dialogue from the model
card (97.6 s).

| | Max gap | Mean gap | Segments |
|---|---|---|---|
| Frozen tolerance (2 × torch bf16 noise) | 0.292 | 1.6e-3 | identical |
| FLEURS EN | 2.7e-6 | 8e-9 | identical |
| FLEURS FR | 2.3e-6 | 3e-9 | identical |
| 8-voice dialogue | 1.5e-2 | 4.5e-5 | 1 frame of 10 ms flipped (p_ref = 0.502) |

On the dialogue, the gap stays at 4e-6 over the first two chunks. It originates
at the 2nd cache compression, which separates two scores 1e-7 apart (frames
574 and 587); the torch reference itself changes selection and flips
2 frames under a noise of 2e-6 on the probabilities. This is a near-tie of the
AOSC score, not a computation error; the test accepts it only for frames within
0.01 of the threshold (qualification added after the measurement).

Throughput, 1 h of audio (repeated dialogue), load < 2: **5.7 s** end to end
with Metal (CPU mel 0.05 s). Torch f32 reference (forward only, mel excluded):
28.7 s on CPU, **3.5 s on MPS**. saragossa is therefore 1.6× slower than torch
MPS: the head (projection, conv1d, classifier) goes through per-op GEMMs with
a CPU round trip, and the input LayerNorm and the cache stay on CPU, at every
27.2 s chunk. TODO: fuse the head into the encoder's command buffer.

French: the language is not published. On the 5 FR clips, each clip gets a
single speaker (purity 1.0) and the model finds 3; the three grouped clips have
a median F0 of 173 to 183 Hz, the other two 273 and 108 Hz. FLEURS does not
give speaker identity: no exact DER, coherent grouping. In English, 3 speakers
for 5 clips, with a clip grouping at 127, 155 and 175 Hz, less obvious.

## Proposal: attributed transcription (not implemented)

Whisper's `verbose_json` segments (PR #231: `start`, `end`, `text` per
segment, no `word` granularity) merge on CPU, without rerunning a model:

1. Diarize and transcribe the same array of 16 kHz samples; diarization gives
   `p[t, k]` every 10 ms.
2. For each Whisper segment `[s, e)`, sum `p[t, k]` over its frames and
   assign the speaker with the highest cumulative activity (`speaker`), with
   `speaker_confidence` = share of that mass. Summing probabilities rather than
   thresholded segments keeps a decision when no frame exceeds 0.5.
3. If two speakers each exceed 30% of the mass, cut the segment at the
   smoothed argmax change (median over 0.3 s) and split the text in proportion
   to durations, to the nearest word. Exact splitting will wait for word-level
   timestamps.
4. Additive field in the response: `segments[].speaker` (integer in order of
   arrival) and `speakers[]` at the top; `response_format=verbose_json` +
   `diarize=true` on `/v1/audio/transcriptions`, active only with
   `--diar-model`. Streaming mode stays out of scope until streaming AOSC is
   exposed.
