#!/usr/bin/env bash
# Ignored real-model tests: cooperative lock required.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
export SARAGOSSA_REQUIRE_REAL_MODELS=1
export SARAGOSSA_REQUIRE_METAL=1
export HF_HUB_OFFLINE=1
export CARGO_NET_OFFLINE=true
log_dir=${NIGHTLY_LOG_DIR:-target/nightly-real}
mkdir -p "$log_dir"
log_file="$log_dir/$(date -u +%Y%m%dT%H%M%SZ)-$$.log"

# The libtest filters are combined into a single invocation (union without duplicates).
# gpulock owns the process group and forwards signals to its children.
set +e
python3 -I -B "${GPU_LOCK_TOOL:-$root/tools/gpulock.py}" run \
    --owner "${GPU_LOCK_OWNER:-nightly-real}" --prio "${GPU_LOCK_PRIO:-5}" -- \
    taskpolicy -b cargo test --locked --release --all-features -- \
    --ignored live_ golden_ quality_ external_ --test-threads=1 --nocapture \
    2>&1 | tee "$log_file"
rc=${PIPESTATUS[0]}
set -e
if [[ "$rc" == 0 ]] && grep -Eiq "(^|[[:space:]])skip:" "$log_file"; then
    printf "nightly-real: precondition skipped despite strict mode\n" | tee -a "$log_file"
    rc=1
fi
printf "nightly-real rc=%s\n" "$rc" | tee -a "$log_file"
exit "$rc"
