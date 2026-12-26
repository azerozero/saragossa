#!/usr/bin/env bash
# Run from the checkout root. See docs/perf/olala-ops.md for the PR gate.
# Usage: bash scripts/check_olala_ops.sh {identity|synthetic} NEW_LOG_DIR BASELINE_CHECKOUT
#        bash scripts/check_olala_ops.sh {witness|real} NEW_LOG_DIR
set -euo pipefail

mode=${1:-}
logs=${2:?supply a new log directory}
baseline=${3:-}
case "$mode" in
  witness) baseline=. ;;
  identity|synthetic) : "${baseline:?supply the witness-only checkout}" ;;
  real)
    : "${SARAGOSSA_OLALA_DIR:?set the bf16 checkpoint directory}"
    : "${SARAGOSSA_OLALA_GREEDY:?set the greedy fixture path}"
    : "${SARAGOSSA_OLALA_CORPUS:?set the corpus fixture path}"
    ;;
  *) echo "expected identity, synthetic, witness or real" >&2; exit 2 ;;
esac
if [[ $mode != real ]]; then
  # The same pre-migration sources with the original or folded rustfmt changes.
  case "$(git -C "$baseline" rev-parse 'HEAD^{tree}')" in
    ba388ba35a09de01f1d4d9dfdf9e18271a1d08d5|d9290f04897f076000dc79fee652dfbfd4de4b9b) ;;
    *) echo "expected the pinned pre-migration Olala witness tree" >&2; exit 2 ;;
  esac
  git -C "$baseline" diff --quiet HEAD --
  diff -qr "$baseline/tests/fixtures/olala_mini" tests/fixtures/olala_mini
fi
mkdir "$logs"
logs=$(cd "$logs" && pwd -P)
# Isolate both canonical and deprecated flags. Keep the explicit real inputs.
while IFS= read -r key; do
  case "$key" in
    SARAGOSSA_OLALA_DIR|SARAGOSSA_OLALA_GREEDY|SARAGOSSA_OLALA_CORPUS) ;;
    SARAGOSSA_*|RETI_*|OLALA_EXPECT_OPS) unset "$key" ;;
  esac
done < <(compgen -e)
export SARAGOSSA_REQUIRE_METAL=1 SARAGOSSA_RUST_GPU_TIMESTAMPS=0
switches=(ARENA_COMPILE EXPERT_COMPILE LINEAR NORM KV_RING SCAN MOE_PLAN MOE_PRODUCTS MOE_COMBINE)
witness=decode_resident::olala::session_tests::witnesses::olala_session_bits_digest_synthetic
{
  git rev-parse HEAD
  git status --short --untracked-files=no
  if [[ $mode != real ]]; then
    git -C "$baseline" rev-parse HEAD
    shasum -a 256 tests/fixtures/olala_mini/*
    echo 'capacity=32 calls=2,8,31,32,33,1,1 heads=greedy,seeded seed=0x51ad draw=3'
  else
    shasum -a 256 "$SARAGOSSA_OLALA_DIR"/{config.json,model.safetensors} \
      "$SARAGOSSA_OLALA_GREEDY" "$SARAGOSSA_OLALA_CORPUS" | awk '{print $1}'
    echo 'quant capacity=256 calls=600,8x1,greedy state=Upstream'
  fi
  rustc -vV
  sw_vers
  xcrun --show-sdk-version
  LC_ALL=C system_profiler SPDisplaysDataType -json | python3 -I -B -c '
import json, sys
devices = json.load(sys.stdin)["SPDisplaysDataType"]
if not devices:
    # NOTE: hosted macOS runners expose a paravirtual GPU with no display
    # entry; both arms still run on that one device, so this stays a record.
    print("GPU unlisted by system_profiler")
for device in devices:
    print("GPU", device["_name"], device.get("spdisplays_metal", ""))
'
  echo "profile=${OLALA_CARGO_PROFILE:-test} features=metal,devtools timestamps=0"
  printf 'RUSTFLAGS=%s\n' "${RUSTFLAGS:-}"
} > "$logs/environment.txt"

select_ops() {
  local key
  for key in "${switches[@]}" SHADOW; do
    unset "SARAGOSSA_OPS_$key"
    if [[ $1 != unset ]]; then
      export "SARAGOSSA_OPS_$key=0"
      if [[ $1 == all && $key != SHADOW || $1 == "$key" ]]; then
        export "SARAGOSSA_OPS_$key=1"
      fi
    fi
  done
  case "$1" in
    unset) export OLALA_EXPECT_OPS=default ;;
    off) export OLALA_EXPECT_OPS=off ;;
    all) export OLALA_EXPECT_OPS=all ;;
    *) export SARAGOSSA_OPS_SHADOW=1 OLALA_EXPECT_OPS="$1" ;;
  esac
}

run_tests() {
  local log="$logs/$1.log"
  shift
  if [[ $mode == real || $log == "$logs"/tails-* ]]; then
    set -- "$@" decode_resident::olala::session_tests::witnesses::runner_selection_matches_process
  fi
  # NOTE: real weights in the debug profile take hours; both arms of a
  # comparison always share one profile, recorded in environment.txt.
  local profile=()
  [[ ${OLALA_CARGO_PROFILE:-test} == release ]] && profile=(--release)
  local cmd=(cargo test --locked ${profile[@]+"${profile[@]}"} --lib --features 'metal,devtools' -- --include-ignored --exact
    "$@" --test-threads=1 --nocapture)
  if [[ -n ${OLALA_GPU_LOCK:-} ]]; then
    cmd=(python3 -I -B "$OLALA_GPU_LOCK" run --owner "${OLALA_LOCK_OWNER:-olala-check}"
      --prio "${OLALA_LOCK_PRIO:-25}" -- nice -n 10 env CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}"
      "${cmd[@]}")
  fi
  "${cmd[@]}" 2>&1 | tee "$log"
  # A misspelled exact filter silently selects zero tests.
  grep -Fq "test result: ok. $# passed;" "$log"
  if [[ $mode == real || $log == "$logs"/tails-* ]]; then
    grep -Eq "olala-selection-ok $OLALA_EXPECT_OPS$" "$log"
  fi
}

compare() {
  python3 -I -B scripts/compare_olala_witnesses.py "$@"
}

if [[ $mode == synthetic ]]; then
  suite=(
    test_support::fast_math::effective_fast_math_requires_both_site_and_runtime_permission
    decode_resident::olala::quant_tests::affine_expert_kernels_match_f32_on_dequantized_bitwise
    decode_resident::olala::session_tests::olala_online_attention_session_synthetic
    decode_resident::tests::grouped_arena_pipelines_preserve_bits_synthetic
    decode_resident::tests::split_q_gate_matches_cpu
    decode_resident::tests::apply_attn_gate_matches_cpu
    decode_resident::tests::rms_norm_rope_decode_matches_cpu
    decode_resident::tests::rope_append_kv_matches_rope_then_append_bitwise
    decode_resident::tests::attention_decode_matches_cpu_len64
    decode_resident::tests::attention_decode_bf16_matches_cpu_len64
    decode_resident::tests::attention_decode_2pass_matches_cpu_len4096
    decode_resident::tests::attention_decode_2pass_bf16_matches_cpu_len4096
    decode_resident::tests::attention_decode_2pass_d128_matches_cpu_len4096
    decode_resident::tests::attention_decode_2pass_d128_bf16_matches_cpu_len4096
  )
  while read -r name; do
    suite+=("$name")
  done < <(awk '$1 ~ /^decode_resident::olala::/ {print $1}' .github/workflows/gpu-synthetic.yml)
  # The workflow is authoritative for ignored synthetic Olala cases.
  [[ ${#suite[@]} -gt 14 ]]
else
  suite=("$witness")
fi

if [[ $mode != real ]]; then
  for math in 0 1; do
    export SARAGOSSA_RUST_METAL_FAST_MATH=$math
    select_ops unset
    # NOTE: Cargo hashes workspace members without their path, so a shared
    # target directory lets the baseline binary stand in for the candidate.
    (cd "$baseline" && CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-target}-baseline" \
      run_tests "before-$math" "$witness")
    # A cached candidate binary must never stand in for the old witness.
    if grep -Fq 'olala-replay-ok ' "$logs/before-$math.log"; then
      echo "candidate replay marker in pre-migration log" >&2
      exit 1
    fi
    [[ $mode != witness ]] || continue
    for arm in unset off all; do
      select_ops "$arm"
      label="$arm-$math"
      if [[ $arm == unset ]]; then
        run_tests "$label" "$witness"
      else
        run_tests "$label" "${suite[@]}"
      fi
      grep -Eq "olala-replay-ok $OLALA_EXPECT_OPS 12$" "$logs/$label.log"
      compare "$logs/before-$math.log" "$logs/$label.log"
    done
    if [[ $mode == identity ]]; then
      # Keep the all-on process coverage outside mini's supported shapes.
      run_tests "tails-$math" \
        decode_resident::tests::grouped_arena_pipelines_preserve_bits_synthetic \
        decode_resident::olala::moe::tests::olala_grouped_experts_synthetic \
        decode_resident::olala::moe::tests::olala_ops_grouped_simd_synthetic \
        decode_resident::olala::mamba::scan_tests::olala_ops_scan_continuation_synthetic
      continue
    fi
    # Arena compilation has a separate resident A/B test in the suite.
    for name in "${switches[@]:1}"; do
      select_ops "$name"
      label="shadow-$name-$math"
      run_tests "$label" "$witness"
      grep -Eq "olala-shadow-ok $name 12$" "$logs/$label.log"
    done
  done
  exit 0
fi

suite=(
  decode_resident::olala::session::olala_projection_routing_golden_real
  decode_resident::olala::session_tests::olala_session_bits_digest_real
  decode_resident::olala::session_tests::olala_session_reorg_matches_bits_real
  decode_resident::olala::session_tests::olala_session_greedy_matches_llamacpp_real
  decode_resident::olala::session_tests::olala_session_xp_chunk_smoke_real
  decode_resident::olala::session_tests::olala_session_chunked_prefill_matches_token_by_token_real
  decode_resident::olala::session_tests::olala_session_chunked_prefill_1024_matches_token_by_token_real
  decode_resident::olala::session_tests::olala_mamba_decode_identity_real
  decode_resident::olala::corpus_tests::olala_corpus_v3_real
  decode_resident::olala::corpus_tests::olala_corpus_quant_real
)
# NOTE: The old blocked f32 fallback could change the exact digest with
# fast math off. The digest, reorg, routing and v3 corpus tests were checked
# in both modes; the rest of this suite was measured with fast math on.
# OLALA_REAL_MATH=1 limits a run to the production mode.
for math in ${OLALA_REAL_MATH:-0 1}; do
  export SARAGOSSA_RUST_METAL_FAST_MATH=$math
  for arm in off all; do
    select_ops "$arm"
    label="$arm-$math"
    export SARAGOSSA_OLALA_QUANT_JSON="$logs/$label-quant.json"
    run_tests "$label" "${suite[@]}"
    for bits in 4 8; do
      export SARAGOSSA_OLALA_QUANT_TEST=$bits
      run_tests "$label-u$bits" \
        decode_resident::olala::quant_tests::olala_quantized_session_matches_dequantized_exact_real
    done
    unset SARAGOSSA_OLALA_QUANT_TEST
    sed -nE 's/^.*((fingerprint|routes) [^,]+, chunks [0-9]+: [0-9a-f]{16})$/\1/p' \
      "$logs/$label.log" > "$logs/$label.bits"
    [[ $(wc -l < "$logs/$label.bits") -eq 22 ]]
  done
  diff -u "$logs/off-$math.bits" "$logs/all-$math.bits"
  diff -u "$logs/off-$math-quant.json" "$logs/all-$math-quant.json"
  for bits in 4 8; do
    compare --quant "u$bits" "$logs/off-$math-u$bits.log" "$logs/all-$math-u$bits.log"
  done
done
