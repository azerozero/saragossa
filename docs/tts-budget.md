# Audio server TTS budget

`POST /v1/audio/speech` computes its budget from the cleaned text:
`min(800, max(160, 2 × number of Unicode characters))`. The rule follows
Réti's two frames per character; the engine's historical cap (800) stays
stricter than Réti's (2 000). At 12.5 frames/s, 800 frames represent 64 s,
against 12.8 s for the old default of 160.

A positive integer value of `SARAGOSSA_TTS_MAX_FRAMES` replaces the
computation, even below the floor of 160, and is then capped at 800. A missing,
zero, invalid or `usize`-overflowing value falls back to the proportional
computation. `SARAGOSSA_TTS_MAX_FRAMES=160` restores the previous budget.

A successful synthesis returns the WAV with HTTP 200, even if it is truncated.
The header
`X-Saragossa-TTS-Frame-Limit-Reached: true` indicates that the effective budget
was hit as the stop cause: the audio may be incomplete. It is `false`
for EOS and for the anti-repetition guard, even on the last frame.
The same flag is available in `TtsSynthesisOutput::frame_limit_reached`,
in batch and in streaming, taking the clone's internal caps into account.
The anti-repetition guards are unchanged, so `false` does not certify
an end by EOS. `X-Saragossa-TTS-Stop-Reason` and
`TtsSynthesisOutput::stop_reason` distinguish `eos`, `repeat` and `cap`
(see [the generation policy](tts-generation.md)).
Adding the fields requires updating the literal constructions
of this struct in Rust clients.

The library's explicit budgets, the clone's adaptive cap, the codec
kill-switches and the resident/per-op fallbacks are kept. The server
now also applies the 800 cap to VoiceDesign mode and to overrides.

## Memory at the cap: static audit

For the 24 kHz codec, 1 920 samples/frame and 16 groups:

- 800 frames give 1 536 000 samples, that is 6 144 000 bytes of f32 PCM
  (5.86 MiB), and 3 072 044 bytes of PCM16 WAV. The codes take 51 200 bytes
  excluding vector allocations. PCM and WAV coexist during the response.
- The f32 talker KV needs `2 × layers × KV_heads × head_dim ×
  (prefix + 800) × 4` bytes. The resident allocation uses a checked addition
  and its existing memory guard keeps the per-op fallback.
- Codec prefix attention allocates one score row at a time, at most
  `800 × 4 = 3 200` bytes; its time is quadratic, its score storage is not.
  Q/K/V and the activations stay linear in the number of frames.
- One buffer of the last codec stage is `6 144 000 × channels` bytes. For
  scale, 64 channels represent 375 MiB **per buffer**, not for the whole
  engine. The GPU pool keeps several sizes and several temporaries:
  the final PCM is therefore not an estimate of the memory peak. Going from 160
  to 800 multiplies the duration-dependent sizes by five; the weights are
  constant. The frame bound does not bound the input text embeddings.

These counts come from the allocations in `tts_codec.rs`, `tts_codec_gpu.rs`
and `decoder/resident/setup.rs`, without loading a model. The RSS/Metal peak
depends on the checkpoint dimensions and remains to be measured. The ignored
test `tts::tests::codec::codec_at_server_frame_cap` forces the codec to 800
frames for this check; it fails if the snapshot or the Metal codec is missing.

This isolated test does not measure the server's worst case. Still to be
recorded, for each targeted checkpoint and machine:

- the process RSS/footprint peak and the Metal allocations at load,
  during prefill/talker, during codec decoding and during WAV encoding/sending,
  with weights, KV, pool, temporaries and PCM/WAV all alive at once; in unified
  memory, do not add RSS and Metal as disjoint consumptions;
- the same peaks cold and then after several requests of different sizes,
  at budgets 160 and 800, with the resident paths and then their existing
  fallbacks, to include the buffers kept by the pools;
- a full synthesis that really reaches 800 frames (an early EOS stop
  does not validate this case), as well as the longest text prefix accepted by
  the route. The frame limit alone gives no global memory bound.

Record the checkpoint, its dimensions, the tokenized prefix length,
the number of frames obtained, the active flags, the RAM and the peaks per
phase. The test below covers neither the talker/KV nor the server's PCM/WAV
coexistence; its success is not enough to declare the cap memory-safe.

```sh
CARGO_NET_OFFLINE=true SARAGOSSA_REQUIRE_REAL_MODELS=1 taskpolicy -b cargo test --lib tts::tests::codec::codec_at_server_frame_cap -- --ignored --exact --nocapture
```
