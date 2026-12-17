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
All others contribute 128. Both passes use a fresh cache, the same first
call of at most 4,096 tokens, then one input per call, even past EOS.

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
