# Qwen vision: porting contract, step 0

Base: `bdc2dadc3cbc6351d23aa4ec672beb9ebd5e8580`. Vision is not implemented
end to end in the engine. This document freezes the weights, the reference and
the gates needed for the port. The [CPU image
preprocessing](vision-preprocess.md) is available on already decoded RGB input;
it is not a parity of the Rust ViT encoder. Results: [step 0](vision-stage0.md),
[embeddings supplied to the LLM](vision-llm.md) and [step 3](vision-stage3.md).

## Verified inventory

The [exhaustive manifest](../tests/fixtures/vision/manifest.json) contains the
original and canonical names, shapes, dtypes, shards, offsets and SHA256 of
**every vision payload**, as well as the SHA256 of the headers, configurations,
tokenizers and processors. All root safetensors headers are walked,
independently of the HF index. The text weights are neither loaded nor hashed:
their full identity must accompany the logits.

| Checkpoint | Effective type | ViT depth / width / MLP | Heads / dimension | Projection | Identified tensors |
|---|---|---|---|---|---|
| Qwen3.8-27B-BF16 | qwen3_5 | 27 / 1152 / 4304 | 16 / 72 | 5120 | 333 / 333 |
| Qwen3.6-35B-A3B-4bit | qwen3_5_moe | 27 / 1152 / 4304 | 16 / 72 | 2048 | 333 / 333 |
| THX-02 | thx02 → backbone qwen3_5 | 24 / 1024 / 4096 | 16 / 64 | 2560 | 297 / 297 |
| d3-flash | qwen3_5 | 27 / 1152 / 4304 | 16 / 72 | 4096 | 333 / 333 |

All **1,296 tensors are BF16**, including the ViT of the quantized Qwen3.6
checkpoint. The contract expects `12 × depth + 9` tensors. No unknown, missing
or duplicated vision tensor is tolerated in a present encoder.

- Qwen3.8: prefix `model.visual.`; THX/d3: `visual.`.
- Qwen3.6: `vision_tower.`; the MLX convolution `[out,T,H,W,in]` must be
  transposed to `[out,in,T,H,W]` before the reference computation. The other
  convolutions are already HF `[out,3,2,16,16]`.
- All linear matrices are `[out,in]`, with QKV fused in that order.
- Learned position `[2304,hidden]`, that is 48 × 48; no DeepStack.
- Do not confuse the Transformers version declared in a checkpoint with the
  one that produces the reference. Both appear in the manifest.

The known profiles are validated by the Rust loader, with shapes, BF16, payload
sizes, prefixes and exhaustive presence. A vision configuration can remain in
a **text-only** export **with no vision tensor at all**; this case does not
make vision available. Validation works on the headers, without allocating the
weights. The tests use the four real inventories and negative mutations
(missing tensor, shape, dtype, prefix or unknown name).

## Image preprocessing

RGB uint8, `patch_size=16`, `temporal_patch_size=2`, `merge_size=2`.
Never reuse the generic default of 14. Bounds: 65,536 to 16,777,216
pixels for Qwen3.8/3.6; maximum 1,638,400 for THX and d3. The d3 processor
file announces a higher maximum: its local runtime contract imposes 1,638,400.
The SHA of this source file is kept, without running it.

`smart_resize` first rounds H/32 and W/32 to the **even half** (round half to
even), as Python does, then multiplies by 32. Above the maximum, use `floor`
after proportional reduction, with each dimension at least 32; below the
minimum, use `ceil` after proportional enlargement. A ratio above 200 is
rejected. The reference backend is torchvision, **antialiased** bicubic.

Two distinct gates:

1. Without resize, dimensions that are multiples of 32 and within bounds:
   max-abs ≤ 1e-6 on the normalized pixels and the patches. Mathematical
   normalization `(pixel/255 - 0.5)/0.5`; processor 5.8.1 fuses it into
   `(pixel - 127.5)/127.5` in f32.
2. With resize: at most **one uint8 level**, that is ≤ 1/255 after converting
   the uint8 output to [0,1]. This does not mean 1/255 of a whole level.
   Do not apply the first gate to resized images.

The image is duplicated over T=2. The row order before the ViT is
`[block_h,block_w,intra_h,intra_w]`; each row contains
`[C,T,patch_h,patch_w]`, that is 1,536 values. The grid is `[1,H/16,W/16]`.
Four neighboring rows grouped 2×2 produce one LLM row.

## Encoder and spatial positions

Biased Conv3D with kernel and stride `(2,16,16)`, equivalent to a projection
of the flattened patches. Addition of the learned table, bilinearly
interpolated. The indices and weights of `fast_pos_embed_interpolate` are
**exported from the installed Python function, per grid**. A naive derivation
of `torch.linspace` in Rust differs by 1 ulp: the Rust encoder reproduces the
upper half computed by FMA (see below). The tables are `[4,H×W]`, before the
2×2 permutation; neighbor order: low h/w index, h/w+1, h+1/w, h+1/w+1. Sum in
the Python order, then permute the rows. For a future BF16 capture, the
interpolation weights are converted by Python to the dtype of the learned
table; the current fixtures are f32.

**ViT RoPE**: `head_dim = hidden/heads`, generator dimension `head_dim/2`,
θ=10,000. Frequencies `theta^(-arange(0,dim,2)/dim)`.
Concatenating the h then w frequencies gives `emb` of width `head_dim/2`
(h half, w half), then `cat(emb,emb)` of width `head_dim`.
Apply `q*cos + rotate_half(q)*sin`, same for k; `rotate_half([a,b])=[-b,a]`.
This is not a rotation by adjacent pairs. Positions in the 2×2 order of the
patches; q/k are converted to f32 during the rotation, then back to the dtype.

**Non-causal** full attention, no window, separated per temporal grid through
`cu_seqlens`. LayerNorm with bias, epsilon 1e-6. Biased MLP, GELU-tanh.
Merger: LayerNorm **before** grouping, 4×hidden concatenation, projection
4×hidden → 4×hidden, **exact** GELU, projection → LLM width.
The learned table, the patch embed and the merger are part of the vision
identity.

## f32 CPU encoder and frozen threshold

`saragossa::vision::encoder::VisionEncoder` loads the BF16 vision tower
promoted to f32 (about 4 bytes per parameter, 1.8 GB for 27 × 1152) and
`encode(&PreprocessedImage)` returns the embeddings after the merger,
`[H/16 × W/16 / 4, LLM width]`. Images only (T=1); no Metal.
The interpolation tables are recomputed in Rust by reproducing PyTorch 2.12's
f32 `torch.linspace` on arm64 CPU: the upper half `47 − step × k` is fused
there (FMA, a single rounding). The unfused formula diverges by one ulp from
15 patches per side. The tests require bit-for-bit equality with the three
exported tables and with torch's fingerprint for n = 2..1024.

Threshold **frozen before the first comparison** against real weights, per
image: `‖rust − ref‖₂ / ‖ref‖₂ ≤ 1e-4` and `max|rust − ref| ≤ 1e-3 × max|ref|`.
It covers the order of f32 reductions and the approximate `erf` (1.2e-7); it
will never be widened after the fact. The ignored test
`vit_matches_transformers_embeddings` (`SARAGOSSA_VISION_VIT_DIR`) first
identifies the fixtures' checkpoint by the SHA256 of each payload and refuses
the comparison if a single one differs.

## Injection and LLM M-RoPE

Replace the embeddings of `<|image_pad|>` / `<|video_pad|>` while keeping the
delimiters and the media order. The number of placeholders must be exactly
`T×H×W/4`; no silent padding or trimming.
Keep `mm_token_type_ids`: text 0, image 1, video 2.

M-RoPE only concerns the **full-attention layers, one in four**.
The linear layers do not apply RoPE. Positions `[3,batch,seq]`:
text identical on t/h/w; image `(t,h,w)` on the merged grid, shifted by the
current cursor; the following text resumes after the maximum coordinate.
Interleaved sections `[11,11,10]`, θ=1e7, rotary fraction 0.25 of the text
head_dim 256. The prefill must accept **per-row positions**: its current scalar
`position_offset` cannot represent an image.

In decode, the three axes equal `pos + rope_delta`, with
`rope_delta=max(position_ids)+1-non_pad_length`. A single integer per request
is enough for MTP, DFlash, batches and snapshots. The delta can be
**negative**. The KV address follows the token count, never the RoPE position.

Step 3 depends on step 0, **not on the Metal encoder of step 2**: the exported
Python embeddings can be injected directly. Six prefixes per model include
three multi-image cases; their tokens, spans, positions, deltas and 16 forced
decode tokens are provided. They do not yet include the logits or the BF16
thresholds. The LLM oracle must be measured over the whole vocabulary, in full
and chunked prefill, then forced decode.

Calibrate the BF16 goldens **only once per model**, before the Rust comparison,
on the same weights and prefixes as the f32 reference: RMS/max-abs of the
logits, max-abs of the probabilities; thresholds frozen at exactly 2× the
observed noise. Version these thresholds with the Transformers SHA and the
weight identity. For Qwen3.6, dequantize the same text weights to isolate the
BF16 noise from the quantization error. No recalibration to make Rust pass.
The f32 embeddings of this step do not claim to calibrate these logits.

Lift the MTP/DFlash ban from step 3 on, after an A/B test **with an image**,
acceptance, rejection and rollback; there is no need to wait for step 5.
Qualify batches, cancellation, eviction and slot reuse separately.

## Cache and snapshots

`BlockHash::chain` accepts the hash of the **media content and of the
processing parameters** at the block where `<|image_pad|>` starts. The producer
includes order, grids, timestamps, versions and the identity of the vision
weights. Two different images with the same placeholders cause a cache miss;
an identical image allows a hit at a safe boundary.

The **v5** snapshot manifest keeps `rope_delta`, the per-row positions, the KVs
and the recurrent states. Resuming before/after an image block is tested;
internal boundaries are rejected. For non-causal THX/d3, cache the vision
embeddings, not a causal KV prefix.
The [internal LLM path](vision-llm.md) is decoupled from the ViT; the media
transport remains closed.

## Video and decision

Video stays out of step 0's execution. Contract to port: uniform sampling
`linspace(...).round()` with round half to even, 2 fps, bounds of 4-768 frames,
effective availability bounds, repetition of the last frame if needed.
Resize budget on T×H×W: 4,096-25,165,824. Mean timestamp per pair,
rendered `<x.x seconds>`, followed by a vision block. Each block counts as T=1
for M-RoPE; absolute time belongs to the text. MVP: 16 frames / 2,048 vision
tokens. d3-specific contract: 2 fps, 32 frames, 200,704 pixels/frame.
THX reads its joint markers, d3 the last token per question; preserve the
non-causal masks, calibration and option order.

## Reproducible reference and limits of step 0

[vision.py](../tools/goldens/vision.py) runs only with `-I -B`, without pip.
Set `REF_PYTHON` to the existing reference interpreter and `MODEL_ROOT` to the
local read-only folder. Example from the repository:

```sh
"$REF_PYTHON" -I -B tools/goldens/vision.py inventory \
  --model-root "$MODEL_ROOT" --output tests/fixtures/vision
"$REF_PYTHON" -I -B tools/goldens/vision.py capture \
  --model-root "$MODEL_ROOT" --output tests/fixtures/vision
"$REF_PYTHON" -I -B tools/goldens/test_vision.py
```

PyTorch 2.12.0, Transformers 5.8.1, CPU eager f32, four threads,
deterministic algorithms. The SHA256 of the installed sources and their
aggregate fingerprint are versioned; the wheel provides no Git SHA, flagged by
`transformers_git_sha: null`. Do not present the content SHA256 as an upstream
commit identifier. The capture script is itself fingerprinted.

The initial capture environment did not contain torchvision. The three
deterministic images 256×256, 224×320 and 320×224 need no resize. The processor's
fused normalization and permutation are reproduced explicitly; the tests check
the pixels, the temporal duplication and the patch order independently. This
initial capture runs no resize gate. The fixtures of the [CPU
preprocessing](vision-preprocess.md) separately add the PIL and torchvision
references and the resize gates of step 1. The Rust bicubic equals torchvision
(0 uint8 levels); PIL, informative, differs from it by 2 levels (see the
preprocessing report).

The 12 embeddings are computed by the installed vision model, with the real
BF16 weights promoted to f32 and loaded one by one; no full LLM and no code
present in a checkpoint is instantiated or run. The tables are captured in the
local variables of the installed function; their replay is verified bit for
bit. Images, patches and outputs are little-endian `.bin` files with
shapes/dtypes/SHA256 in JSON files. No weights are copied into the repository.

`VISION=0` is the default: text loading is kept, vision weights are recognized
and verified without being consumed. `VISION=1` explicitly refuses loading
because vision is not implemented; an invalid value is rejected.
The prompt encoders of `ModelAssets` reject image_pad/video_pad, and the API
rejects image/video blocks before loading rather than ignoring them.
The low-level primitive on ids/embeddings remains a text API: it does not
interpret media. The `VISION` flag is part of the runtime fingerprint of the
snapshots.
