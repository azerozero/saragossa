#!/usr/bin/env bash
# Launches mlx_lm.server (mlx-lm 0.32.2) for the competitor bench.
#
# Usage: launch_mlx.sh MODE PORT CTX [ARGS...]
#   MODE: ar (only mode: mlx-lm 0.32.2 drops the checkpoint's mtp.* weights
#         and has no DFlash2 drafter)
#   CTX : ignored (the server has no --max-kv-size: unbounded KV, no
#         rotation).
#   ARGS: grid settings (--prefill-step-size...).
set -euo pipefail
source "$(dirname "$0")/paths.sh"

mode="$1"
port="$2"
shift 3

if [[ "${mode}" != "ar" ]]; then
  echo "mlx-lm: unsupported mode: ${mode}" >&2
  exit 3
fi

run_engine "${MLX_VENV}/bin/python" -I -m mlx_lm.server \
  --model "${MLX_CKPT}" --host 127.0.0.1 --port "${port}" \
  --decode-concurrency 1 --prompt-concurrency 1 --prompt-cache-size 0 \
  --temp 0 --top-p 1 --top-k 0 --min-p 0 \
  --chat-template-args '{"enable_thinking":false}' \
  "$@"
