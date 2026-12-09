# Qwen image preprocessing on CPU

The numerical contract is described in [vision-spec.md](vision-spec.md).
This step covers preprocessing, not the ViT encoder.

## RGB input and decoding

`Cargo.lock` contains no PNG or JPEG decoder (`image`, `png`,
`jpeg-decoder` and `zune-jpeg` are absent). No dependency is added.
The caller must therefore provide already decoded uint8 RGB pixels, in HWC
order, without padding. PNG/JPEG files are not accepted directly.
Decoding remains to be integrated once suitable crates are allowed.

## Resize reference

The Pillow captures, `Image.Resampling.BICUBIC` on uint8 RGB, are kept.
A second reference uses torchvision 0.27.0 with PyTorch 2.12.0 on CPU:
contiguous uint8 NCHW tensor, batch size 1, `transforms.v2.functional.resize`,
`BICUBIC`, `antialias=True`, before f32 conversion and fused normalization.
This is the pipeline of the [HF 5.8.1 backend](https://github.com/huggingface/transformers/blob/v5.8.1/src/transformers/image_processing_backends.py)
called by the [Qwen2VL processor](https://github.com/huggingface/transformers/blob/v5.8.1/src/transformers/models/qwen2_vl/image_processing_qwen2_vl.py).
The sizes come from the `smart_resize` already captured; no processor or
weights downloaded from a checkpoint are run.

The specified gate is one uint8 level (1/255 in [0,1]). The Rust bicubic
reproduces torchvision **exactly** (0 levels on the four images and the six
probes): normalized weights, quantized to int16 with the highest precision
common to the axis that fits under 32,768, symmetric rounding, horizontal pass
then vertical pass, each pass rounded and saturated to uint8. PIL fixes 22
bits; the PIL/torchvision gap reaches 2 levels (`ties`, `tiny`). The PIL
captures are now informative only: their tests no longer assert on the resize.

## Interface and reproduction

With the Cargo feature `vision` (enabled by default),
`saragossa::vision::preprocess` exposes `RgbImage::from_rgb8(height, width,
pixels)` and `preprocess(&image, ImageProfile)`. The profiles `Qwen38`, `Qwen36`,
`Thx02` and `D3Flash` set the bounds of the contract. The output contains
`grid_thw = [1,H/16,W/16]` and `pixel_values`, a flattened matrix
`[H/16 × W/16,1536]`: rows `[block_h,block_w,intra_h,intra_w]`, columns
`[C,T,patch_h,patch_w]`. Normalization comes before the ×2 temporal repetition.
The intermediate steps `resized(profile)`, `normalize_and_repeat(profile)`
and `into_patches(profile)` allow comparing the captures. The last two
explicitly require a profile and check its pixel cap before any output
allocation. An overflow returns
`InferError::VisionPixelBudget { pixels, max_pixels }`, without allocating a
message. Normalization allocates 24 bytes per pixel; the permutation makes two
f32 buffers coexist, so at most 48 bytes per pixel (768 MiB for Qwen, 75 MiB
for THX/d3), not counting the RGB input already provided by the caller.
The `smart_resize` minimum does not apply to the intermediate steps.
Zero dimensions, wrongly sized RGB buffers and misaligned patches are
rejected. An 8192×8192 image is rejected before the f32 allocation.

The [fixtures](../tests/fixtures/vision/preprocess/manifest.json) contain
12 synthetic images, 6 filter probes (strong downscale, one-pixel axis,
single-axis resize), 60 dimensions computed by the installed `smart_resize`
function and the 256 f32 normalization levels. The manifest keeps the versions
and SHA256 fingerprints of the generator, the Python source, the pixels and
the patches. The `torchvision_reference` section adds four images (one without
resize) and the six probes, under 1 MiB of RGB in total, with versions,
parameters, fingerprints and the PIL/torchvision gap per capture.
No weights or GPU device are needed.

Set `REF_PYTHON` to an environment containing torch 2.12.0,
torchvision 0.27.0, Pillow 12.2.0 and NumPy (version recorded in the manifest).
The additional generator checks the existing PIL captures without modifying
them:

```sh
taskpolicy -b "$REF_PYTHON" -I -B tests/fixtures/vision/preprocess/generate_torchvision.py
CARGO_BUILD_JOBS=4 taskpolicy -b cargo fmt --all -- --check
CARGO_BUILD_JOBS=4 taskpolicy -b cargo clippy --all-targets --all-features -- -D warnings
CARGO_BUILD_JOBS=4 taskpolicy -b cargo test --release --no-default-features --features vision --lib vision::preprocess
```

The CPU tests are not ignored. They check every pixel and every patch value,
and validate the order against the fingerprints of the PyTorch permutation.
They distinguish the f32 gate without resize from the uint8 gate with resize.

Local measurement with Pillow 12.2.0, PyTorch 2.12.0 and Transformers 5.8.1:
maximum gap **0 in f32** on the 256 levels and on the pixels/patches of the
5 fixtures without resize. The 60 dimensions and the grids/orders of the 12
images match the Python reference exactly. Against torchvision 0.27.0, the
maximum is **0 uint8 levels**; against PIL, it reaches 2 levels on the resize
(informative). The captures without resize keep the f32 gate at 1e-6.
