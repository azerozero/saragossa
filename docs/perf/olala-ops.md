# Olala operations migration

The eight Olala switches default to on; `SARAGOSSA_OPS_ARENA_COMPILE`
defaults to off because it also changes other resident models. Set `0` or
`1` before starting the process. Each enables one change independently of the model's
precision, routing and fusion settings.

| Variable | With `1` |
| --- | --- |
| `SARAGOSSA_OPS_ARENA_COMPILE` | Compile the resident arena in three libraries instead of twenty. This affects other resident models too. |
| `SARAGOSSA_OPS_EXPERT_COMPILE` | Compile the eight packed expert entries in one precise library. |
| `SARAGOSSA_OPS_LINEAR` | Use the shared projection plan and the existing per-call precision selector. |
| `SARAGOSSA_OPS_NORM` | Plan scaled queries and recurrent B/C normalization. |
| `SARAGOSSA_OPS_KV_RING` | Plan shifted KV writes and raw history. |
| `SARAGOSSA_OPS_SCAN` | Plan MIMO history slots and scan bindings. |
| `SARAGOSSA_OPS_MOE_PLAN` | Select expert dispatch and tile bounds in the shared planner. |
| `SARAGOSSA_OPS_MOE_PRODUCTS` | Encode the two routed products through the shared bindings. |
| `SARAGOSSA_OPS_MOE_COMBINE` | Encode folded or ordered weighted sums through the shared bindings. |

## Pull request gate

Require the **Olala pre-migration identity** job and the local synthetic
run below before accepting a migration. Use the same Metal device and
toolchain for both checkouts. The runner rebuilds the pre-migration witness
from its pinned source tree. Commit `cf4498fa` contains the instrumentation
from `768cc67d` with formatting folded in. Its parent is `c359616b`.
Keep that witness commit accessible when publishing this series.

```bash
git worktree add --detach ../olala-before cf4498faca0355debc4d54e1e5788546d629dc5f
bash scripts/check_olala_ops.sh synthetic ../olala-synthetic ../olala-before
```

Choose a fresh log directory. The script respects `CARGO_TARGET_DIR` and
`CARGO_BUILD_JOBS`. To serialize work on a shared machine, set
`OLALA_GPU_LOCK` to the absolute path of `tools/gpulock.py`. The optional
`OLALA_LOCK_OWNER` and `OLALA_LOCK_PRIO` default to `olala-check` and `25`.

The CI job uses `identity` in place of `synthetic`. Both runs compare the
baseline with clean unset, explicit zero and all enabled, in fresh processes
with global Metal fast math separately set to 0 and 1. Each comparison
requires twelve matching pairs of bit and dispatch fingerprints across
six configurations and two state modes. Compare only within a math mode.
Retain the environment record, fixture hashes and logs with the PR evidence.
A standalone `witness` run only records the old tree.

Both the `cf4498fa` witness and the shadow replay include
`OlalaFast::EXACT` in the Exact and Upstream state modes. The widest
projection in `olala_mini` has K=128. The old fast f32 kernel requires
K divisible by 512, so the exact arm already used `dense_matmul_rhs_t_f32`.
Keep all twelve comparisons intact. The synthetic linear test also checks
K=1024, where the old selector could choose blocked accumulation. It checks
the dispatch and output bits with `SARAGOSSA_OPS_LINEAR` off and on,
including singleton rows and declined NAX requests.

The full synthetic run also isolates each of the eight Olala switches.
Test-only `SARAGOSSA_OPS_SHADOW` requires an independent expected selection
and a completion record for all twelve pairs. Arena compilation has its own
resident test. On a device with grouped NAX support, require
`olala-grouped-nax dispatched=16 fallback=false` for the skewed product
test. A fallback result covers only the fallback. Run the NAX check on
capable hardware before claiming that path.

## Real checkpoint gate

For checkpoint qualification, set `SARAGOSSA_OLALA_DIR` to the bf16 model
directory and `SARAGOSSA_OLALA_GREEDY` and `SARAGOSSA_OLALA_CORPUS` to the
corresponding fixture files. Keep checkpoint evidence local.

```bash
bash scripts/check_olala_ops.sh real ../olala-real
```

Require matching off/on logits, valid state, routes, weights and margins,
greedy token and dispatch fingerprints for each packed width. The runner
also checks the historical bf16 fingerprints and corpus metrics. The
dequantized oracle retains its own KL and argmax thresholds.
