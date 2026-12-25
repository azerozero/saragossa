#!/bin/sh
# Keep the shell entry point and the command's original standard input.
set -eu
exec python3 -I -B "$(dirname "$0")/build_slot.py" "$@"
