#!/bin/bash
# Keep the entire recording, including the launched command, under gpulock.
set -euo pipefail
umask 077

usage() {
    echo 'Usage: metal_trace.sh record --output DIR [--time-limit 30s] [--timeout 300]
                             [--owner metal-trace] [--prio 15]
                             [--shader-timeline[=FILE.tracetemplate]] -- COMMAND [ARG ...]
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
owner=metal-trace
prio=15
template='Metal System Trace'
while [[ $# -ge 2 && $1 != -- ]]; do
    case $1 in
        --output) out=$2; shift 2 ;;
        --timeout) timeout=$2; shift 2 ;;
        --owner) owner=$2; shift 2 ;;
        --prio) prio=$2; shift 2 ;;
        --time-limit) limit=$2; shift 2 ;;
        --shader-timeline) template=--shader-timeline; shift ;;
        --shader-timeline=*.tracetemplate) template=${1#*=}; shift ;;
        *) usage ;;
    esac
done
[[ -n $out && $# -ge 2 && $1 == -- && $timeout =~ ^[1-9][0-9]{0,8}$ && $limit =~ ^[1-9][0-9]*(ms|s|m|h)$ ]] || usage
[[ -n $owner && $prio =~ ^[0-9]{1,2}$ ]] || usage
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
if [[ $template == *.tracetemplate ]]; then
    [[ -f $template && -r $template ]] || { echo "Unreadable template: $template" >&2; exit 1; }
elif ! xcrun xctrace list templates | grep -Fx 'Metal System Trace' >/dev/null; then
    echo "Missing Xcode template: Metal System Trace" >&2
    exit 1
fi
mkdir -p -- "$out"
# The wrapper calls gpulock.main with a cleanup hook in the lock holder.
exec python3 -I -B "$tools/metal_trace_record.py" run --owner "$owner" --prio "$prio" --timeout "$timeout" -- \
    python3 -I -B -c "$load_check" python3 -I -B "$tools/metal_trace_record.py" --record \
    "$template" "$limit" "$out" "$@"
