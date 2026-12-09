# Qwen3-TTS generation

On `/v1/audio/speech`, `voice` selects a key of `talker_config.spk_id` for
CustomVoice (case-insensitive). Without this field, the speaker is `serena`.
An unknown voice (including `alloy`, `nova` and the other OpenAI names) falls
back to Serena, with HTTP 200 and the header
`X-Saragossa-TTS-Voice-Fallback: <requested voice>` in both WAV and streaming
modes. The original cause is kept in the stderr diagnostic. Control bytes,
non-ASCII bytes and `%` in the name are encoded as `%HH` in this header. A
valid request does not carry this header. Every request without a voice
restores the default; a previous voice does not persist.
VoiceDesign and Base ignore this field, because they have no named speaker.

The French CustomVoice prefix is: `think, think_bos, language, think_eos,
speaker, pad, bos`. The speaker is a codec embedding of the `spk_id`, not a
text embedding. `DEFAULT_INSTRUCT` conditions VoiceDesign only.
CustomVoice receives no default instruction prefix; an instruction explicitly
passed to `with_voice_design_instruction` remains usable. An empty instruction
adds no user message, as in `mlx_audio`.
Source checked locally: `mlx_audio 0.4.3`,
`tts/models/qwen3_tts/qwen3_tts.py`, `_prepare_inputs` (lines 348–436) and
`_sample_token` (lines 750–780). The speaker uses the codec embeddings and
comes before the pad/bos suffix. The penalty applies once to each identifier
present in the history: multiplication if negative, division otherwise.
SHA-256 of this source:
`fcb37415039f5f0b67377c6fe5cb19010f3d91b7c8a3f1bdc623fccf688e13d2`.
The identifiers come exclusively from the `config.json` of the loaded
snapshot.

VoiceDesign and CustomVoice load `generation_config.json`: `do_sample`,
`temperature`, `top_k`, `top_p`, `repetition_penalty`, the four `subtalker_*`
settings and `max_new_tokens`. If the file is missing, the engine falls back
to the historical greedy generation and warns once on stderr. A file that is
present but unreadable or invalid remains an explicit error. The
[server budgets](tts-budget.md) take priority when they are shorter.
The talker penalty applies to the cb0 tokens already generated, once per
identifier: negative logit multiplied, positive logit divided, before
temperature and top-k/top-p. EOS stays exempt; the code predictor has no
inter-codebook penalty.

Outside cloning, the seed is 0 by default; the `seed` JSON extension accepts
an unsigned integer and is reset for each request. Batch and streaming share
the same policy. `SARAGOSSA_TTS_GREEDY=1` forces the historical oracle on
both levels, with no sampling and no penalty. The methods explicitly named
`synthesize_greedy*` also remain oracles.

In sampled mode, the 15 steps of the code predictor and their sampling fit in
a single command buffer (`SARAGOSSA_TTS_CP_FUSED=0` restores step-by-step
execution with CPU sampling), and the streaming codec runs on a dedicated
thread, overlapping with frame generation (`SARAGOSSA_TTS_CODEC_OVERLAP=0`
makes it synchronous). The greedy path uses neither.

The VoiceDesign and clone audio goldens explicitly call the default path under
the greedy flag (a local override on the test thread). No tolerance or golden
fixture is modified.

The WAV response carries `X-Saragossa-TTS-Stop-Reason: eos|repeat|cap`. When
streaming, this field is announced in `Trailer` and sent after the final
chunk, once the cause is known. A `repeat` stop is always logged, even without
tracing. `X-Saragossa-TTS-Frame-Limit-Reached` stays compatible and is true
only for `cap`; a `repeat` stop on the last frame is still identified as such.
