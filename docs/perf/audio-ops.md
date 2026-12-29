# Whisper and Qwen3-TTS shared operations

The three switches are independent and default to **off**. Set them
before loading a model. The first audio operation caches all three
settings for the process. Use a fresh process for each configuration.

| Switch | What changes when set to `1` |
| --- | --- |
| `SARAGOSSA_OPS_WHISPER_LINEAR` | Resident encoder and cross-attention KV projections use checked GEMM views. Decoder attention and FFN projections use the shared single-row selector. The existing precision policy, bias order and KV offsets still apply. |
| `SARAGOSSA_OPS_TTS_PREDICTOR` | The code predictor uses checked input, QKV, output and codebook projections. Only its executor opts in. A rejected fused layer can fall back before the first KV append. |
| `SARAGOSSA_OPS_AUDIO_CPU` | The CPU codec and Mimi use shared dot products, softmax and erf-based GELU. This includes Mimi's nearest-code search. The speaker encoder shares the attention softmax. |

`src/ops/cpu.rs` also provides [CPU reference and BERT operations](cpu-ops.md).
The audio code chooses the arithmetic before entering Rayon and calls
each implementation directly.
`metal_backend::ops` checks device views and encodes operations into the
caller's command buffer. The model still owns weights, caches and sampling.
The switches leave diarization, the talker, sampling softmax and the order
of random draws unchanged.

## Synthetic witnesses

The ignored Metal tests in `metal_backend::whisper_encode::tests` compare
the original and shared paths without model files or environment setup.
The sparse f32 cases check bias, offset writes and row counts up to 2049.
The two `whisper_na_fc*_synthetic` cases use 65 rows of seeded dense inputs
and weights, expanding 64 to 256 channels and contracting 256 to 64.
They compare every f32 output bit and check orientation against a separate
CPU product of rounded bf16 operands. NA reads transposed weights
`[K,N]`. Decode QMV reads row-major weights `[N,K]`.

On macOS 15 hosts without `metal_tensor`, a test-only scalar Metal kernel
exercises the same NA selector, buffers and 64×32 dispatch grid. That
checks the adapter only. The private hardware run requires native NA
for both shapes. A missing pipeline with a working header fails the test.

`tts_predictor_synthetic` checks rejection before a write, three KV
appends and the layer output. `tts_input_bias_synthetic` and
`tts_qkv_views_synthetic` cover bias placement and distinct Q, K and V
views. CPU tests check scalar results bit for bit, RVQ ties, and the
codec worker's switch selection under both overrides.

## Checkpoint replay

Run the ignored tests with Metal and local snapshots. Compare the frozen
control, the current defaults and each enabled configuration with the
same checkpoint and fast-math setting. `SARAGOSSA_OPS_SHADOW=1` adds a
test-only comparison with a fresh control session. It compares ordered
records without advancing a live cache or sampler twice.

| Witness | What it compares |
| --- | --- |
| `whisper_audio_replay_real` | Tiny or small encoder features, cross-attention context and KV, valid self KV, four prompt logits, a next token and timestamped transcription. The f32 argmax also records the head state and logits separately. |
| `tts_audio_replay_real` | VoiceDesign or CustomVoice predictor logits, ranked distributions and codes for first codebook IDs and seeds 0, 17 and 42. A five-frame sample with seed 17 checks draws, callbacks, batch and stream PCM, and codec state at repeated prefix lengths 1, 4 and 5. |
| `tts_audio_overlap_real` | A fresh synchronous control and an overlapped run with predictor and CPU operations enabled. Compare only the 80 sampled codes and the 9,600 concatenated PCM samples, bit for bit. |
| `tts_clone_replay_real` | Base speaker embedding, Mimi reference codes and CPU codec PCM. |

The full TTS replay pins synchronous two-frame lots on each model, giving
callback sizes of 2, 2 and 1 frames. Production defaults to overlap on
and a first lot of four frames. The overlap witness keeps two-frame lots
to exercise the worker, which may merge pending batches. Callback timing,
batch boundaries and dispatch counts are outside that comparison.

The private runner sets three test-only variables. Leave them unset for
ordinary synthetic tests.

| Variable | Effect |
| --- | --- |
| `OPS9_DRIVER` | Its presence tells the synthetic replay that the runner launches separate arms. Without it, the replay exercises both paths itself. |
| `OPS9_SMALL=1` | Selects `SARAGOSSA_WHISPER_SMALL_DIR` in place of `SARAGOSSA_WHISPER_TINY_DIR`. |
| `OPS9_CUSTOM=1` | Selects `SARAGOSSA_QWEN3_TTS_CUSTOMVOICE_DIR` in place of `SARAGOSSA_QWEN3_TTS_VOICEDESIGN_DIR`. The clone witness uses `SARAGOSSA_QWEN3_TTS_BASE_DIR` independently. |

The checkpoint matrix covers both fast-math settings, selected Whisper
precision policies, fused and general predictor layers, and CPU and GPU
codec prefixes. It checks identity within each configuration. The
Transformers and TTS golden fixtures remain separate quality checks.
These short replays establish neither long-stream coverage nor a speedup.
