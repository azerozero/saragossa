# DFlash drafter: automatic discovery

This search applies to the generic MTP path in `saragossa serve` and
`saragossa run`. [Qwen4 Flash-Next](design/configuration.md#speculative-decoding)
requires an explicit drafter and can use it without an MTP head.

The generic path takes the first match in this order.

1. `SARAGOSSA_RUST_DFLASH_DRAFT_DIR=<folder>`: always takes priority, with no
   compatibility check; an empty value or `0` disables the drafter (no further
   search);
2. the `dflash/` subfolder of the model folder (`<model>/dflash/config.json`
   and `model.safetensors`);
3. the Hugging Face cache (`HF_HUB_CACHE`, `HF_HOME` or `~/.cache/huggingface/hub`):
   a snapshot whose `README.md` declares a `base_model` (`Qwen/Qwen3.8-27B`)
   and whose declared base-model name is a prefix of the model name (`Qwen3.8-27B-4bit`).

A discovered drafter (cases 2 and 3) must match the model's `hidden_size`,
`num_target_layers` and, if it declares one, `vocab_size`; otherwise it is
ignored and the log says so. The drafter is only reachable through the MTP
path: an active MTP head is required (`mtp.safetensors`, or
`SARAGOSSA_RUST_MTP_SIDECAR` for a MoE trunk).

At startup, one line explains the chosen decoding: an embedded MTP head, a DFlash
drafter with its path, or no DFlash drafter (MTP/AR decoding, with the
command that would add one). `saragossa doctor` (advice section)
reports an unquantized model and a missing drafter, with the command to run.
