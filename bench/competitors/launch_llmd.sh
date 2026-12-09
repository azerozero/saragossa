#!/usr/bin/env bash
# Launches llmd (ZML, brew 20261029) for the competitor bench.
#
# Usage: launch_llmd.sh MODE PORT CTX [ARGS...]
#   MODE : ar | native (bf16 MTP head of the NVFP4 checkpoint)
#   CTX  : --max-context-len (llmd defaults to 128000: always set it explicitly)
#   ARGS : grid settings (--token-batch-size, --prefill-chunk-size,
#          --gpu-memory-fraction, --cache-memory-fraction, --topk,
#          --speculative-draft-count), appended after the base.
#
# llmd does not read MLX: nvidia NVFP4 checkpoint (MLP NVFP4 g16, attention
# FP8, bf16 embeddings). Its local chat_template.jinja forces
# enable_thinking=false at the top (original copy: chat_template.jinja.orig).
set -euo pipefail
source "$(dirname "$0")/paths.sh"

mode="$1"
port="$2"
ctx="$3"
shift 3

args=(
  --model="${NVFP4_CKPT}" --listen="127.0.0.1:${port}"
  --batch-size=1 --max-context-len="${ctx}"
)

case "${mode}" in
  ar) ;;
  native) args+=(--speculative-drafter-model=native) ;;
  *) echo "unknown mode: ${mode}" >&2; exit 2 ;;
esac

run_engine llmd "${args[@]}" "$@"
