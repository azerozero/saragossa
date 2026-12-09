#!/usr/bin/env bash
# Launch saragossa serve for the competitor bench.
#
# Usage: launch_saragossa.sh MODE PORT CTX [ARGS...]
#   MODE : ar | mtp | dflash
#   CTX  : ignored (saragossa sizes the KV per request), kept for
#          the launchers' common interface.
# Grid settings passed through the environment, if set:
#   SARAGOSSA_RUST_MTP_MAX_DRAFT (MTP), SARAGOSSA_RUST_DFLASH_TREE (DFlash).
set -euo pipefail
source "$(dirname "$0")/paths.sh"

mode="$1"
port="$2"
shift 3

# Both prefix caches are disabled: the serve one (AR) and the decoder's
# (MTP, DFlash).
export SARAGOSSA_SERVE_PREFIX_CACHE=0
export SARAGOSSA_SERVE_LOG_PROMPT_FINGERPRINT=1
export SARAGOSSA_RUST_PREFIX_CACHE=0
export SARAGOSSA_API_KEY="${SARAGOSSA_API_KEY:-bench}"

case "${mode}" in
  ar)
    export SARAGOSSA_RUST_MTP_DECODE=0
    unset SARAGOSSA_RUST_DFLASH_DRAFT_DIR
    ;;
  mtp)
    export SARAGOSSA_RUST_MTP_DECODE=1
    unset SARAGOSSA_RUST_DFLASH_DRAFT_DIR
    ;;
  dflash)
    # The drafter goes through the MTP path: it requires the head to be loaded.
    export SARAGOSSA_RUST_MTP_DECODE=1
    export SARAGOSSA_RUST_DFLASH_DRAFT_DIR="${DFLASH_DIR}"
    ;;
  *)
    echo "unknown mode: ${mode}" >&2
    exit 2
    ;;
esac

env | grep '^SARAGOSSA_' | grep -v '^SARAGOSSA_API_KEY=' | sort | sed 's/^/bench-env: /' >&2
run_engine "${SARAGOSSA_BIN}" serve --port "${port}" \
  --model "qwen38=${MLX_CKPT}" --preload "$@"
