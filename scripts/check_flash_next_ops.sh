#!/usr/bin/env bash
# Synthetic historical comparison on one runner. The mini fixture toggles
# FAST inside each process. Full preset comparisons need the real checkpoint.
set -euo pipefail
before=$(cd "${1:?supply the frozen checkout}" && pwd -P)
mkdir "${2:?supply a new log directory}"
logs=$(cd "$2" && pwd -P)
[[ $(git -C "$before" rev-parse HEAD) == 68f9abdcdd0d0e7bbd4104f8c657421e73d1fa45 ]]
git -C "$before" diff --quiet HEAD --
diff -qr "$before/tests/fixtures/qwen4exp_mini" tests/fixtures/qwen4exp_mini
while IFS= read -r key; do
    case "$key" in SARAGOSSA_*|RETI_*|OPS6_*) unset "$key" ;; esac
done < <(compgen -e)
export SARAGOSSA_REQUIRE_METAL=1 SARAGOSSA_RUST_GPU_TIMESTAMPS=0
# NOTE: The frozen witness predates the QSA bf16 KV mirror, HC up/mix
# fusion, packed DeltaNet GEMM, folded MoE decode and encode-ahead.
export SARAGOSSA_QWEN4_QSA_BF16_KV=0 SARAGOSSA_QWEN4_HC_UP_MIX=0
export SARAGOSSA_QWEN4_PREFILL_DN_U8_GEMM=0
export SARAGOSSA_QWEN4_MOE_DECODE=0 SARAGOSSA_QWEN4_ENCODE_AHEAD=0
op=decode_resident::flash_next::tests::ops
witness="$op::flash_next_prefill_witness_synthetic"
run() {
    local root=$1 label=$2 count=$3
    shift 3
    local log="$logs/$label.log"
    # Separate artifacts so Cargo cannot reuse a test executable from the other tree.
    (cd "$root" && CARGO_TARGET_DIR="$root/target" cargo test --locked --lib \
        --features metal,devtools -- --color never --ignored --exact "$@" --test-threads=1 --nocapture) \
        2>&1 | tee "$log"
    grep -Fq "test result: ok. $count passed; 0 failed; 0 ignored;" "$log"
    if grep -Eiq '(^|[^a-z])skip(:|ped|ping)' "$log"; then exit 1; fi
    sed -n 's/^.*ops6-witness mini /mini /p' "$log" > "$logs/$label.sha"
    [[ $(grep -Ec '^mini (true|false) [0-9]+ [0-9]+ [0-9a-f]{64}$' "$logs/$label.sha") == 14 ]]
    [[ $(cut -d' ' -f1-4 "$logs/$label.sha" | sort -u | wc -l) -eq 14 ]]
}
for math in 0 1; do
    export SARAGOSSA_RUST_METAL_FAST_MATH=$math
    (unset OPS6_ROUTE SARAGOSSA_OPS_LINEAR SARAGOSSA_OPS_SCAN SARAGOSSA_QWEN4_OPS_LINEAR SARAGOSSA_QWEN4_OPS_SCAN
     run "$before" "before-$math" 1 "$witness")
    for olala in 0 1; do
        export SARAGOSSA_OPS_LINEAR=$olala SARAGOSSA_OPS_SCAN=$olala
        for arm in unset zero linear scan both; do
            export OPS6_ROUTE=$arm
            unset SARAGOSSA_QWEN4_OPS_LINEAR SARAGOSSA_QWEN4_OPS_SCAN
            case "$arm" in
                zero) export SARAGOSSA_QWEN4_OPS_LINEAR=0 SARAGOSSA_QWEN4_OPS_SCAN=0 ;;
                linear) export SARAGOSSA_QWEN4_OPS_LINEAR=1 ;;
                scan) export SARAGOSSA_QWEN4_OPS_SCAN=1 ;;
                both) export SARAGOSSA_QWEN4_OPS_LINEAR=1 SARAGOSSA_QWEN4_OPS_SCAN=1 ;;
            esac
            label="$arm-olala$olala-m$math"
            run "$PWD" "$label" 2 "$witness" "$op::flash_next_ops_shadow_synthetic"
            [[ $(grep -c 'ops6-shadow-ok ' "$logs/$label.log") == 2 ]]
            diff -u "$logs/before-$math.sha" "$logs/$label.sha"
        done
    done
done
