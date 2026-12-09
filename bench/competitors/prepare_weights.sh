#!/usr/bin/env bash
# Prepares the llama.cpp GGUFs for the competitor bench, without GPU (CPU and disk).
#
# Inputs: official ggml-org BF16 (trunk and MTP head) and z-lab BF16 DFlash2
# drafter. Outputs in $OUT: pure Q4_0 and Q4_K_M (standard recipe, no imatrix)
# of the trunk, pure Q4_0 of the MTP head, logs and sha256.
#
# Usage: prepare_weights.sh [--check-only]
#   --check-only: sha256 of the inputs only, no quantization.
set -euo pipefail
source "$(dirname "$0")/paths.sh"

DFLASH_GGUF="${GGUF_DFLASH}"
OUT="${GGUF_DIR}"
QUANTIZE="${QUANTIZE:-llama-quantize}"

trunk_bf16="${GGUF_BF16}"
mtp_bf16="${GGUF_MTP_BF16}"

mkdir -p "${OUT}"
cd "${OUT}"

# Input sha256 sums are computed in parallel: 60 GB of reads.
sha_inputs() {
  local file
  for file in "${trunk_bf16}" "${mtp_bf16}" "${DFLASH_GGUF}"; do
    shasum -a 256 "${file}" &
  done
  wait
}

sha_inputs | tee inputs.sha256
if [[ "${1:-}" == "--check-only" ]]; then
  exit 0
fi

"${QUANTIZE}" --version 2>&1 | tee quantize-version.txt || true

# Trunk, nominal budget close to MLX u4 gs64: all quantizable tensors in
# Q4_0 (block 32, f16 scale), embeddings and output head included.
"${QUANTIZE}" --pure "${trunk_bf16}" Qwen3.8-27B-Q4_0-pure.gguf Q4_0 \
  2>&1 | tee quantize-Q4_0-pure.log

# Trunk, standard community recipe (k-quant mix), no imatrix.
"${QUANTIZE}" "${trunk_bf16}" Qwen3.8-27B-Q4_K_M.gguf Q4_K_M \
  2>&1 | tee quantize-Q4_K_M.log

# MTP head: same nominal precision as mtp.safetensors (u4 affine gs64).
"${QUANTIZE}" --pure "${mtp_bf16}" mtp-Qwen3.8-27B-Q4_0-pure.gguf Q4_0 \
  2>&1 | tee quantize-mtp-Q4_0-pure.log

shasum -a 256 Qwen3.8-27B-Q4_0-pure.gguf Qwen3.8-27B-Q4_K_M.gguf \
  mtp-Qwen3.8-27B-Q4_0-pure.gguf | tee outputs.sha256
