# Olala v4 calibration and fork control

## Freeze the development set

Run from this directory in the pinned export environment. Keep all data
outside the checkout. Use the same campaign lock as for reference exports.
Supply every distinct pilot with a separate `--pilot`. Older pilot manifests
with valid checksums are accepted only for source exclusion.

```sh
python -I -B calibrate_v4.py "$SRC" "$CAL" --pilot "$P" --prepare-only
python -I -B calibrate_v4.py "$SRC" "$CAL" --pilot "$P"
```

The first command needs only the tokenizer and NumPy. It seals the plan
before inference. The second verifies it and runs both passes. Repeat the
second command to resume at a prompt boundary. A completed calibration
cannot be overwritten. Use a fresh directory for a changed design.

The pinned v3 file supplies 113 prompts. Only T generates their 127 forced
continuation IDs. The old fork completions and scores are ignored. Keep all
related long v3 excerpts together for the KL floors. Sort the other prompts
by SHA-256 of their canonical IDs and reserve indices 0, 5, 10, … for the
margin. Each subset also gets four independent documents from the source
pool, one per domain. Allocate the longest slots first, breaking ties by
source fingerprints after sorting by length. Reject reused documents, text,
token fingerprints and overlapping prompt prefixes using the v4 exclusions.

| Subset | Prose | Code | Chat | Tools | Total prompts | Scored rows |
|---|---:|---:|---:|---:|---:|---:|
| Floors | 31,745 | 8,192 | 4,096 | 4,096 | 98 | 13,440 |
| Margin | 4,096 | 31,745 | 4,096 | 8,192 | 23 | 3,840 |

The domain columns give prompt lengths for the additional documents.
Each 31,745-token prompt contributes 1,024 rows, reaching 32,768 tokens.
All others contribute 128. Both passes start with a single full prompt,
then feed one token per scored call, even past EOS. Above 4,096 tokens
only the attention queries are blocked. The [v4 protocol](../../docs/perf/olala-v4.md)
specifies the memory bounds and cache handoff.

## Qualify long prompts before calibration

Use a pinned development plan for IDs, including an older plan if needed.
Run each command under the campaign lock in the pinned export environment.
Use a fresh calibration directory for the new protocol.

```sh
python -I -B probe_tail.py "$CAL" --case long-floors-prose --tokens 6144
python -I -B probe_tail.py "$CAL" --case long-floors-prose --tokens 32768 --timing-only
```

The first probe runs blocked prefill, plain eager prefill and the historical
4,096-token prefill with a single-token tail in separate processes. Check
`eager_to_blocked` first. Expect KL near 1e−12 or smaller for row zero and
the next two identical forced inputs. Investigate larger differences before
using T. `single_to_blocked` measures the effect of changing the prompt
schedule. Each comparison gives full-vocabulary KL in nats, maximum absolute
logit error, top-one agreement, byte equality and the prompt speed ratio.
Load time is excluded. Peak RSS includes model load and is reported in bytes.

Above 8,192 tokens the probe requires `--timing-only` and runs only the
blocked path. For 32,768 it takes the 31,745-token prompt and its 1,023
independent continuation IDs in one call. No decode fits after that call.
The probe writes no shards.

## Measure reference noise

T uses the pinned four-thread CPU f32 exporter. The second pass computes
each f32 linear projection as two f32 products split halfway along the
reduction dimension, adds their results in f32, then applies bias once.
The exact-arithmetic result is unchanged. The grouping changes rounding
even on BLAS implementations that parallelize only across output rows.
Thread count, model code, explicit bf16 casts and disabled TF32 stay fixed.
This measures sensitivity to one reduction order. It does not qualify a
second implementation or bound every possible f32 error.

* Compute full-vocabulary KL(T ‖ perturbed) in nats with f64 log-softmax.
  Take the 99th percentile across prompt means for `mean_floor`, and the
  99th percentile across within-prompt 99th percentiles for `p99_floor`.
* Pool the separate margin rows. For T's winning token a and runner-up b,
  measure `abs((T[a] - T[b]) - (R[a] - R[b]))` in logit units. Preserve a
  and b through rank changes, breaking T ties by lowest token ID. Take the
  99.9th percentile for `margin`.

All quantiles use linear interpolation. Nonpositive or nonfinite estimates
stop publication. Per-prompt summaries hash the forced IDs and both logit
streams. The sealed `calibration.json` binds them to the selection. No candidate output
enters this calculation. Rejudge the pilot with the frozen estimates.

```sh
python -I -B judge_v4.py "$P" "$PT" "$PE" "$PX" "$REPORT" --calibration "$CAL/calibration.json"
```

Include both `--calibration "$CAL/calibration.json"` and `--exclude "$CAL"`
when building a powered hold-out. A sealed judge always uses its manifest.

## Long-context paired variance

Use the fresh short pilot corpus `$P`, its calibrated judge report `$REPORT`,
its paired `$DOWNSTREAM` report, and the same replay executable `$R`.
Run these steps sequentially under the campaign lock. Use a fresh directory
`$L` outside the checkout. The builder reads the frozen calibration plan
and verifies the sample checksums. It selects only the eight independent
documents in the table above. No new documents are drawn.

```sh
python -I -B long_dev_v4.py "$CAL" "$P" "$L/corpus"
python -I -B export_v4.py "$L/corpus" "$L/T"
python -I -B replay_v4.py "$L/corpus" "$L/T" "$R" E "$L/E"
python -I -B replay_v4.py "$L/corpus" "$L/T" "$R" X "$L/X"
python -I -B judge_v4.py "$L/corpus" "$L/T" "$L/E" "$L/X" "$L/kl.json"
python -I -B power_v4.py "$P" "$REPORT" "$DOWNSTREAM" "$L/power.json" \
  --long-dev "$L/corpus" "$L/kl.json" --min-paired-sd .005 --delta .0002 \
  --min-absolute-sd .005 --absolute .002 --min-discordance .05 --loss 0
```

The samples retain T hashes and scalar observations. Re-export the
2,816 full-vocabulary rows. Each regenerated f32 shard must match the
original T hash before publication or reuse. Allow about 4.8 GiB for T,
E and X together. A long run accepts only E/X, has no downstream tasks
and produces no KL verdict. Its prompts contributed to the calibration.
Excluding the parent calibration also excludes every long prompt.

`long_dev.paired_sd` is the sample standard deviation (divisor 7) of the
eight within-prompt differences, mean KL(T ‖ X) minus mean KL(T ‖ E).
Each prompt has one vote. `absolute_sd` uses the eight X means. Treat both
as noisy development estimates. The power command above uses the largest
of each short SD, long SD and planning floor. It keeps the stated effect
assumptions and records the two estimates and input hashes. Check the
resulting prompt and task counts before freezing the design.

### Rerun generation with the preceding KL evidence

For the development protocol immediately before sequential testing, keep
the old short and long KL reports in place. Rebuild the pilot with the
same sources, seed, binaries, task count and exclusion list. Use fresh
output paths. The old request envelope and scores are ineligible. Run
each command under the campaign lock in the pinned export environment.

```sh
python -I -B build_v4.py "$SRC" "$P" --seed "$PILOT_SEED" --replay-bin "$R" --serve-bin "$SERVE"
python -I -B downstream_v4.py "$P" "$SERVE" "$DEV/downstream"
python -I -B power_v4.py "$P" "$OLD/kl.json" "$DEV/downstream/downstream.json" "$DEV/power.json" \
  --kl-pilot "$OLD/corpus" --long-dev "$OLD/long/corpus" "$OLD/long/kl.json" \
  --min-paired-sd .005 --delta .0002 --min-absolute-sd .005 --absolute .002 \
  --min-discordance .05 --loss 0
```

Inspect the [generation diagnostics and sequential design](../../docs/perf/olala-v4.md#development-before-sealing)
before opening the hold-out. The power artifact pins the spending rule,
information times, boundaries and inflation. Build the sealed corpus with
the new pilot and power artifact, the original calibration and all
development exclusions. Use the [sequential runner](../../docs/perf/olala-v4.md#sealed-sequential-protocol)
for all five logit streams.

## Export the fork control

The original server goldens retain only the top 20 log probabilities.
The exporter compiles a C++17 reader against the pinned fork and checks
the original BF16 GGUF by SHA-256. BF16 describes the weights. The reader
uses the fork's default recurrent state precision and writes raw f32 logits.
Pass `--lib` to select shared libraries built with `-DGGML_METAL=OFF` for a
CPU-only build. The reader disables layer, KQV and operation offload.

```sh
python -I -B fork_export_v4.py "$C" "$T" "$FORK" --lib "$CPU_BUILD/bin"
```

Each process consumes the validated T sequence directly, in prompt batches
of up to 512 tokens followed by single forced tokens. The final prompt
logits form row zero. There is no tokenization, sampling or early EOS stop.
Use `--case NAME` for a probe. Repeating the command verifies complete shards
before skipping them. Pass `--fork "$FORK"` to the judge alongside the
upstream bf16 control. Neither control affects the calibration.
