# Compare campaign summaries over time

Collect files, campaign directories or quoted globs with Python 3.9 or later.
Choose output paths outside the checkout. The report opens offline and
contains inline SVG, the measurement table and no scripts.

```sh
out=$(mktemp -d)
python3 -I -B tools/perf_history.py "$campaigns"/*/run/result.json \
  "$campaigns"/*/run/analysis.json --jsonl "$out/history.jsonl" --html "$out/history.html"
open "$out/history.html"
```

For a mix of result types, pass a quoted glob such as `"$campaigns/*/run"`.
A directory selects `result.json` and `analysis.json` there and in its
`run/` child. In their absence it reads `tables.md`. A Markdown file can
also be passed directly. Avoid combining a rounded table with the JSON
that produced it. Use a prior JSONL file as another input when extending a
history. Output files are replaced, so choose different paths from the inputs.

Each line has `commit`, `date`, `model`, `cell`, `metric`, `median`, `ci` and
`regression`. The collector also accepts a JSON array of those rows.
It sorts chronologically and removes duplicate records.

- A list of cells uses name and input length. A dictionary of cells keeps
  its keys. Each arm has a separate series, including same-binary controls.
  A paired ratio, speedup or gain has its own metric and `estimate`. Its
  median is null. The comparison CI belongs to that estimate alone.
- `ci95`, `ci` or `ci_low` and `ci_high` supply confidence bounds. The
  streaming campaign's `low` and `high` and the table's bracketed min–max
  are stored as `range`. Missing intervals stay null. Missing samples,
  raw blocks, tokens, environment settings and per-request hashes are skipped.
- Each observation is compared with the preceding measured day for that
  metric, model and cell. A red triangle means its upper CI is strictly
  below **every** lower CI on that day. A missing CI on the preceding day
  prevents comparison. Same-day points never replace one another as a
  baseline. Touching intervals and observed ranges never qualify.
  Lower latency or memory use may be desirable.
- Metadata comes from the summary, arm revisions in `session.json` or
  `inputs.json`, and the matching engine in `freeze.json`. A model directory
  contributes only its last component. Missing revisions are null and
  missing model names are `unknown`. Use `--commit`, `--model` and `--date`
  for missing metadata. Otherwise the day comes from a date-prefixed path
  component or the file's UTC modification date. Supply a model name before
  comparing unrelated campaigns whose metadata is incomplete.

Choose two distinct outputs. Neither may alias a summary or an automatically
read sidecar, including through hard links. The collector accepts up to
1,024 summaries, 16 MiB including sidecar reads and 20,000 measurements
before deduplication. Each normalized measurement is limited to 4,096 JSON
characters. Both files are staged before publication. A limit, parse or
rendering error preserves previous results. Each replacement is atomic
individually.
