# MTP heads in the main shards

The current MTP loader cannot reliably load a head spread across the main
shards with different quantizations per module. Automatic detection stays
limited to sidecars. Adding positive detection in `assets.rs` would not make
this format loadable.

## What is already supported

`normalize_mtp_sidecar_key` in `src/decoder/mtp.rs` turns
`language_model.mtp.*` into `mtp.*`, so the prefix is not the blocker.
`dense_from_tensors` can load `fc`, both `pre_fc_norm_*`, the attention and
MLP projections of `layers.0`, and the norms including `norm`.
It accepts a mix of dense matrices and u4 affine matrices.

## What is missing for the mixed inline format

1. **A multi-shard source.** `MtpWeightsInfo.path` names a single file;
   `MtpHead::from_sidecar_with` opens one `LazySidecar`, whose views use a
   single header and a single descriptor. We need a key → shard → offset
   resolution, limited to MTP tensors, with duplicate detection and payload
   validation. Pointing at the shard that contains `fc` loses the tensors in
   the other shards. Direct reads into Metal must keep the right file for
   each weight, scale and bias.
2. **Per-module quantization.** `load_mtp_linear` imposes `Some(4)` in
   `infer_mtp_affine_layout`, then `bits=4` in both the CPU and Metal
   constructors. It does not receive the `quantization` block of
   `config.json`. The helpers `quant_params_for` and `quant_override_usize`
   in `src/qwen_loader.rs` handle these parameters for the trunk, but the
   MTP path does not call them. We must pass the global values and the
   overrides of each real `language_model.mtp.<module>` key, then check
   bits, mode, group and logical shape before allocating. Inferring only the
   group with `bits=4` gives the wrong width for u5/u6/u8 matrices.
3. **Loading oracles.** A fixture spread over at least two shards, with
   dense norms, projections of several quantizations, a duplicated key, a
   missing tensor and inconsistent metadata, must cover the CPU loader and
   the Metal views. The identity of the norm conventions must also be
   checked against the checkpoint reference; the dense path currently uses a
   heuristic on the mean.

The format described for `Jundot/Qwen3.8-27B-oQ4e-mtp` falls under these
limits. This conclusion comes from the local loading path; it is not a
validation of that checkpoint's files. Renaming a shard to
`mtp.safetensors` fixes neither the split nor the per-module bits.
