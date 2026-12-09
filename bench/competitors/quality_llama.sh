#!/usr/bin/env bash
# GGUF quality (llama-perplexity, KL) and llama-bench line, under the GPU lock.
#
# Usage: quality_llama.sh OUT_DIR [PORT]
#   Corpus: $WIKITEXT_TEST (paths.sh), sha256 checked by quality.py.
# 1. Blocking check: corpus ids according to llama-server (/tokenize) equal to
#    those of the HF tokenizer, otherwise stop before any PPL.
# 2. BF16 is the reference: its logits are saved once, then pure Q4_0 and
#    Q4_K_M are compared against it (PPL, KL, identical top-1).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "${here}/paths.sh"

out="$1"
port="${2:-18081}"
mkdir -p "${out}"
venv=("${MLX_VENV}/bin/python" -I -B)

python3 -I -B "${here}/night_checks.py" power
llama-server -m "${GGUF_Q4_0}" --host 127.0.0.1 --port "${port}" -np 1 -c 4096 \
  > "${out}/llama-ids-server.log" 2>&1 &
server=$!

# Escalating stop: SIGTERM, 30 s, then SIGKILL; fails if the PID survives.
stop_server() {
  kill "${server}" 2>/dev/null || return 0
  for _ in $(seq 30); do
    kill -0 "${server}" 2>/dev/null || { wait "${server}" 2>/dev/null || true; return 0; }
    sleep 1
  done
  kill -9 "${server}" 2>/dev/null || true
  sleep 2
  if kill -0 "${server}" 2>/dev/null; then
    echo "llama-server ${server} survives SIGKILL" >&2
    return 1
  fi
}
trap stop_server EXIT
deadline=$((SECONDS + 600))
until curl -sf "http://127.0.0.1:${port}/health" > /dev/null; do
  kill -0 "${server}" 2>/dev/null || { echo "llama-server stopped" >&2; exit 1; }
  if ((SECONDS > deadline)); then
    echo "llama-server not ready within 600 s" >&2
    exit 1
  fi
  sleep 1
done
python3 -I -B "${here}/night_checks.py" power
"${venv[@]}" "${here}/quality.py" llama-ids "${WIKITEXT_TEST}" "${port}" | tee "${out}/llama-ids.json"
stop_server
trap - EXIT

common=(-f "${WIKITEXT_TEST}" -c 512 --chunks 32 -ngl all -fa on -b 512 -ub 512)
python3 -I -B "${here}/night_checks.py" power
llama-perplexity -m "${GGUF_BF16}" \
  "${common[@]}" --kl-divergence-base "${out}/bf16.kld" 2>&1 | tee "${out}/ppl-bf16.log"
for name in Q4_0-pure Q4_K_M; do
  python3 -I -B "${here}/night_checks.py" power
  llama-perplexity -m "${GGUF_DIR}/Qwen3.8-27B-${name}.gguf" "${common[@]}" \
    --kl-divergence-base "${out}/bf16.kld" --kl-divergence 2>&1 | tee "${out}/ppl-${name}.log"
done

# Usual community reference, next to the client table (outside T1).
for name in Q4_0-pure Q4_K_M; do
  python3 -I -B "${here}/night_checks.py" power
  llama-bench -m "${GGUF_DIR}/Qwen3.8-27B-${name}.gguf" -p 4096 -n 400 -fa 1 -ngl 99 -r 3 \
    -o json 2>&1 | tee "${out}/llama-bench-${name}.json"
done
