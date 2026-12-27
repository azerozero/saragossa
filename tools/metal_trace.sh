#!/bin/bash
# Keep the entire recording, including the launched command, under gpulock.
set -euo pipefail
umask 077

usage() {
    echo 'Usage: metal_trace.sh record --output DIR [--time-limit 30s] [--timeout 300] -- COMMAND [ARG ...]
       metal_trace.sh export FILE.trace DIR' >&2
    exit 2
}

tools=$(cd "$(dirname "$0")" && pwd)
case ${1:-} in
    export)
        [[ $# == 3 ]] || usage
        exec python3 -I -B "$tools/metal_trace_export.py" "$2" "$3"
        ;;
    record) shift ;;
    *) usage ;;
esac

if [[ ${GPU_LOCK_HELD+x} ]]; then
    echo 'Refusing a nested GPU lock (GPU_LOCK_HELD is set).' >&2
    exit 1
fi

out=
limit=30s
timeout=300
while [[ $# -ge 2 && $1 != -- ]]; do
    case $1 in
        --output) out=$2; shift 2 ;;
        --timeout) timeout=$2; shift 2 ;;
        --time-limit) limit=$2; shift 2 ;;
        *) usage ;;
    esac
done
[[ -n $out && $# -ge 2 && $1 == -- && $timeout =~ ^[1-9][0-9]{0,8}$ && $limit =~ ^[1-9][0-9]*(ms|s|m|h)$ ]] || usage
shift

# Repeat after queueing, immediately before starting the recorder.
load_check='
import os, sys
load = os.getloadavg()[0]
if not 0 <= load < 2:
    sys.exit(f"Refusing Metal trace at one-minute load {load:.2f} (limit 2.00)")
if len(sys.argv) > 1:
    os.execvp(sys.argv[1], sys.argv[1:])
'
python3 -I -B -c "$load_check"
template='Metal System Trace'
templates=$(xcrun xctrace list templates)
if ! grep -Fxq "$template" <<< "$templates"; then
    echo "Missing Xcode template: $template" >&2
    exit 1
fi
mkdir -p -- "$out"
# The wrapper calls gpulock.main with a cleanup hook in the lock holder.
exec python3 -I -B "$tools/metal_trace_record.py" run --owner metal-trace --prio 15 --timeout "$timeout" -- \
    python3 -I -B -c "$load_check" python3 -I -B "$tools/metal_trace_record.py" --record \
    "$template" "$limit" "$out" "$@"
