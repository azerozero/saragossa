#!/usr/bin/env bash
# Launches llama-server (llama.cpp) for the competitor bench.
#
# Usage: launch_llama.sh FORMAT MODE PORT CTX [ARGS...]
#   FORMAT: q4_0 (pure Q4_0, similar nominal budget) | q4_k_m (standard recipe)
#   MODE  : ar | mtp | dflash
#   ARGS  : grid settings (-ub, -b, -bs, --spec-draft-n-max, -ctxcp...),
#           appended after the base, so they take precedence.
set -euo pipefail
source "$(dirname "$0")/paths.sh"

format="$1"
mode="$2"
port="$3"
ctx="$4"
shift 4

case "${format}" in
  q4_0) model="${GGUF_Q4_0}" ;;
  q4_k_m) model="${GGUF_Q4_K_M}" ;;
  *) echo "unknown format: ${format}" >&2; exit 2 ;;
esac

# Common base: one slot, everything on the GPU, no prompt cache (neither slot
# nor RAM), no context shift, MLX checkpoint template without thinking,
# neutral sampling by default (each request also sets its own parameters).
args=(
  -m "${model}" --host 127.0.0.1 --port "${port}"
  -np 1 -ngl all -fa on -c "${ctx}"
  -ctk f16 -ctv f16
  --no-cache-prompt -cram 0 --no-context-shift
  --jinja --chat-template-file "${MLX_CKPT}/chat_template.jinja"
  --reasoning off --reasoning-format none
  --temp 0 --top-k 0 --top-p 1 --min-p 0 --repeat-penalty 1 -s 0
)

case "${mode}" in
  ar) ;;
  mtp)
    args+=(--spec-type draft-mtp -md "${GGUF_MTP}" -ngld all -ctkd f16 -ctvd f16)
    ;;
  dflash)
    args+=(--spec-type draft-dflash -md "${GGUF_DFLASH}" -ngld all -ctkd f16 -ctvd f16)
    ;;
  *) echo "unknown mode: ${mode}" >&2; exit 2 ;;
esac

run_engine llama-server "${args[@]}" "$@"
