# Qwen4 AR and MTP d1 prefill

Run this diagnostic from the worktree root on the campaign Mac with one
release binary built from this revision. Both arms use the same checkpoint,
prompt IDs and FAST settings. Depth 0 selects trunk-only AR. Depth 1 seeds
the MTP history from each completed trunk chunk. The campaign runner gates
each process on load and temperature and saves its stdout and stderr.

```sh
set -eu
main=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")
q="$HOME/.local/share/saragossa/campagnes/2026-12-09/qwen4-35b"
model="$main/models/Qwen4-35B-A3B-oQ4e-mtp"
bin="${CARGO_TARGET_DIR:-$PWD/target}/release/saragossa"
python3 -I -B "$main/tools/gpulock.py" run --owner q4-seed --prio 25 -- \
  cargo build --release
test -x "$bin"
out=$(mktemp -d)
echo "$out"
unset SARAGOSSA_QWEN4_DFLASH_DIR SARAGOSSA_CONFIG
for n in 4096 32768; do
  for arm in warm-0 warm-1 a1-0 b1-1 b2-1 a2-0; do
    python3 -I -B "$main/tools/gpulock.py" run --owner q4-seed --prio 25 -- \
      python3 -I -B "$q/scripts/run1.py" "$out/runs.jsonl" "$n-$arm" -- \
      env SARAGOSSA_QWEN4_PREFILL_PROFILE="${PROFILE:-1}" \
          SARAGOSSA_QWEN4_PREFILL_FAST=1 SARAGOSSA_QWEN4_PREFILL_ROWS=2048 \
          SARAGOSSA_QWEN4_MTP_SEED_STATE_ONLY=1 SARAGOSSA_QWEN4_MTP_SEED_BATCHED=1 \
      "$bin" qwen4-greedy "$model" --backend metal --timings --max-tokens 128 \
        --input-ids "@$q/bench/p$n.ids" --mtp-depth "${arm##*-}" \
      || echo "invalid run: $n-$arm (rerun this length)" >&2
  done
done
grep -E '^(qwen4_prefill_profile |\{.*"prefill_s")' "$out"/*-[ab]*.err
```

Discard the warm-ups. Require valid runs, `rows=2048` in both arms and
2 or 16 chunks for 4,095 or 32,767 prefix tokens respectively. The last
prompt token belongs to the first decode step. A smaller guarded chunk
invalidates the pair. Expect zero seeds for AR and one per chunk for d1.

Compare the two d1 runs' mean `wall_ms` with the two AR runs' mean at each
length. The difference is the change in `trunk_ms` plus `residual_ms` and
`seed_ms`. Trunk includes setup, staging, encoding and completion. Residual
measures the host handoff of resident buffers and successor IDs. Seed includes
all work inside the MTP call, including GPU reads and copies of residuals.
The host wait fields measure only blocking completion after any overlapped
staging, excluding commit and duty pacing. Wait and GPU times overlap and
are already included in the phases.

Repeat with `PROFILE=0` for throughput from `(n - 1) / prefill_s` and compare
the corresponding `.out` token IDs with profiling on and off. The outer CLI
timer also includes writing the diagnostic line when profiling is enabled.
