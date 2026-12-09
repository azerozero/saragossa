# Vision embeddings supplied to the LLM

Media transport stays closed until the Rust ViT is available.
`decoder::vision::prefill_supplied_vision` is an internal qualification entry
point: it takes the ids and the Python embeddings after the merger. It reads
no media file and loads no encoder.

Each image supplies its first placeholder, its T=1/H/W grid, its f32 rows,
the SHA256 of its content and the producer's canonical parameters
(preprocessing, vision weights identity and any timestamps). Placeholders are
counted strictly, spans are ordered and non-finite embeddings are rejected.
The hash also covers the bytes of the embeddings actually injected.

Prefill carries one `(t,h,w)` position per row. Only the full-attention
layers apply M-RoPE: interleaved axes [11,11,10], θ=10⁷, 64 rotated
dimensions in a head of 256, rotate-half partners. Text positions are
identical on the three axes. The Metal path loads the array once and binds
the slice matching each chunk.
Vision prefill keeps Q/K/V in f32, uses f32 Steel for the chunks and the
sequential linear recurrence. These choices keep the precision of the per-op
path under the frozen thresholds; the text NAX selectors are unchanged. The
BF16 prefill mirror and KV storage are excluded for this internal entry
point.

The cache keeps a KV token counter and a signed RoPE delta, kept separate.
`current_pos()` checks `tokens + delta`; decode uses this position on the
three axes. Clone, rollback and reset explicitly keep or clear this context.
The SDPA GPU parameters and the KV addresses stay based on tokens, even with a
negative delta.

The SSD v5 manifest keeps the delta and the positions. Its key authenticates
the positions and the media identities of the covered prefix. A boundary
inside an image is rejected. The v4 format is incompatible. The
`BlockHash::chain` primitive receives media identities at the block of their
first placeholder; without media, the hashed bytes of the text path are
unchanged. The server still refuses media before any multimodal lookup.

## Qualification

- The 24 exported prompts check the positions and the exact insertion.
- The synthetic model checks whole/split prefill, 16 decode steps, delta
  preservation and A/B AR/MTP/DFlash, with acceptance and rollback.
- The synthetic Metal check compares prefill and decode against the CPU.
- `golden::vision::vision_llm_logits_against_frozen_transformers` requires the
  local calibration and compares the full vocabulary, for six prompts and 16
  forced tokens, in per-op prefill and in resident whole/split prefill.

`tools/goldens/vision_llm.py` captures the local dense BF16 Qwen, layer by
layer, with the installed Transformers classes and their cache. It refuses a
quantized model: its reference must be dequantized separately. It runs the
same prefixes in f32 then BF16, records RMS, absolute maximum and maximum
probability error per step, then freezes each threshold at **exactly twice**
the noise. Payloads, executed sources and weights are authenticated by
SHA256. An existing manifest forbids recalibration. Weights stay read-only and
the network is disabled.

The dense Qwen capture contains six prompts and 16 forced steps, with 851 LLM
tensors and 146 Transformers sources fingerprinted. The frozen RMS bounds
range from 0.04493645 to 0.21593164 depending on the prompt and the step; each
state keeps its own three thresholds in the manifest.

Example, to run under the project's GPU lock with a 30-minute ticket:

```sh
"$REF_PYTHON" -I -B tools/goldens/vision_llm.py \
  --model "$SARAGOSSA_QWEN38_BF16_DIR" \
  --fixtures tests/fixtures/vision/Qwen3.8-27B-BF16
cargo test --release --all-features vision_llm_logits_against_frozen_transformers \
  -- --ignored --nocapture
```

The real Qwen3.6 A/B compares 16 AR, MTP and DFlash tokens on cases 0 and 3
(one image, then several images). Natural and forced proposals cover full
acceptance, initial rejection and rejection after partial acceptance; the
token sequences are identical. This qualification covers the ordinary
draft/verifiers of the internal entry point. The GPU-controlled MTP prototype
still explicitly refuses vision caches; its fused path needs a separate
qualification. Media transport stays closed.
The `vision_decode_ab_real_sidecars` test uses `SARAGOSSA_QWEN36_MOE_DIR`,
`SARAGOSSA_RUST_DFLASH_DRAFT_DIR` and, if standard detection does not find the
head, `SARAGOSSA_RUST_MTP_SIDECAR`.

The results and the caveat on the pre-existing f32 text oracle are recorded in
the [stage 3 qualification report](vision-stage3.md).
