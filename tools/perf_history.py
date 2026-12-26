#!/usr/bin/env python3
"""Collect campaign summaries into JSONL and a self-contained SVG report."""

import argparse
from collections import defaultdict
from datetime import date, datetime, timezone
import glob
from html import escape
from itertools import groupby
import json
import math
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from perf_io import atomic_outputs, check_outputs, InputBudget, LimitExceeded

MAX_ROWS = 20_000
MAX_FILES = 1024


def inputs(patterns):
    """Expand quoted globs too. Prefer the unrounded JSON sibling of tables.md."""
    seen = set()
    for pattern in patterns:
        path = Path(pattern).expanduser()
        matches = [path] if path.exists() else map(Path, glob.iglob(str(path), recursive=True))
        matched = False
        for match in matches:
            matched = True
            if not match.is_dir() and match.suffix not in (".json", ".jsonl", ".md"):
                if path.exists():
                    raise ValueError(f"unsupported input {match}")
                continue
            paths = [match]
            if match.is_dir():
                paths = []
                for root in (match, match / "run"):
                    files = [root / name for name in ("result.json", "analysis.json")]
                    paths.extend(p for p in files if p.is_file())
                    if not any(p.is_file() for p in files) and (root / "tables.md").is_file():
                        paths.append(root / "tables.md")
            for candidate in paths:
                canonical = candidate.resolve()
                if canonical not in seen:
                    if len(seen) >= MAX_FILES:
                        raise LimitExceeded(f"more than {MAX_FILES} summaries")
                    seen.add(canonical)
                    yield candidate
        if not matched:
            raise ValueError(f"no match for {pattern}")


def as_dict(value):
    return value if isinstance(value, dict) else {}


def sidecars(path):
    root = path.parent
    pins = root.parent if root.name == "run" else root
    return root / "freeze.json", pins / "inputs.json", root / "session.json"


def sidecar(path, budget):
    return as_dict(json.loads(budget.read(path))) if path.is_file() else {}


def model_name(value):
    if isinstance(value, dict):
        value = value.get("name") or value.get("directory")
    if isinstance(value, str) and value:
        return Path(value).name
    return None


def number(value):
    return type(value) in (float, int) and math.isfinite(value)


def bounds(value):
    if isinstance(value, dict):
        value = [value.get("low"), value.get("high")]
    if isinstance(value, list) and len(value) == 2 and all(map(number, value)) and value[0] <= value[1]:
        return value
    return None


def paired(stats, estimate):
    """Keep the paired bounds separate from observed arm ranges and medians."""
    return dict(estimate=estimate, ci95=stats.get("ci95"), ci=stats.get("ci"),
                ci_low=stats.get("ci_low"), ci_high=stats.get("ci_high"))


def campaign_date(path):
    for part in reversed(path.parts):
        match = re.match(r"(\d{4}-\d\d-\d\d)", part)
        if match:
            return match[1]
    return datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).date().isoformat()


class Campaign:
    def __init__(self, path, document, defaults, budget):
        self.path = path
        self.frozen, pins, session = (sidecar(p, budget) for p in sidecars(path))
        self.arms = as_dict(session.get("arms")) or as_dict(pins.get("arms"))
        self.commit = document.get("commit") or document.get("revision") or defaults.commit
        self.model = (model_name(document.get("model")) or model_name(pins.get("model"))
                      or model_name(as_dict(pins.get("checkpoints")).get("MODEL")))
        self.fallback_model = defaults.model
        self.date = document.get("date") or defaults.date or campaign_date(path)

    def point(self, cell, metric, stats, meta, arm=None):
        """Keep CIs with their actual estimator. A range is never a CI."""
        median = stats.get("median")
        estimate = stats.get("estimate")
        if not number(median) and not number(estimate):
            return
        cfg = as_dict(as_dict(self.frozen.get("configs")).get(meta.get("name")))
        engine = as_dict(as_dict(self.frozen.get("engines")).get(cfg.get("engine")))
        pin = as_dict(self.arms.get(arm))
        revision = (stats.get("commit") or meta.get("commit") or pin.get("revision")
                    or engine.get("commit") or self.commit)
        model = (model_name(stats.get("model")) or model_name(meta.get("model"))
                 or self.model or model_name(cfg.get("model_name")) or self.fallback_model or "unknown")
        day = stats.get("date") or meta.get("date") or self.date
        point = dict(commit=revision, date=date.fromisoformat(str(day)[:10]).isoformat(),
                     model=model, cell=str(cell), metric=str(metric),
                     median=median if number(median) else None,
                     ci=bounds(stats.get("ci95")) or bounds(stats.get("ci"))
                     or bounds([stats.get("ci_low"), stats.get("ci_high")]))
        if point["median"] is None:
            point["estimate"] = estimate
        observed = bounds(stats.get("range")) or bounds([stats.get("low"), stats.get("high")])
        if observed:
            point["range"] = observed
        yield point

    def cell(self, key, data):
        if "length" in data:
            key = f"{key}/{data['length']}"
        arms = as_dict(data.get("arms"))
        for metric, stats in as_dict(data.get("metrics")).items():
            stats = as_dict(stats)
            for effect in ("ratio_B_A", "speedup"):
                if effect in stats:
                    yield from self.point(key, f"{metric}.{effect}",
                                          paired(stats, stats[effect]),
                                          data, as_dict(arms.get("B")).get("binary", "B"))
                    break
            else:
                yield from self.point(key, metric, stats, data)
        for label, arm in arms.items():
            arm = as_dict(arm)
            for metric, stats in as_dict(arm.get("stats", arm)).items():
                if metric.endswith("_median"):
                    metric, stats = metric.removesuffix("_median"), {"median": stats}
                if isinstance(stats, dict) and "median" in stats:
                    yield from self.point(f"{key}/{label}", metric, stats, data,
                                          arm.get("binary", label))
        for metric, value in as_dict(data.get("median_ms")).items():
            yield from self.point(key, f"{metric}_ms", {"median": value}, data)
        for arm, value in as_dict(data.get("median_tok_s")).items():
            yield from self.point(f"{key}/{arm}", "decode_tok_s", {"median": value}, data, arm)
        comparisons = {k: v for k, v in data.items() if "_vs_" in k and isinstance(v, dict)}
        comparisons[""] = data
        for label, comparison in comparisons.items():
            for metric in ("decode", "end_to_end", "http_gain", "paired"):
                item = comparison if metric == "paired" else as_dict(comparison.get(metric))
                gain = item.get("gain_pct", item.get("paired_geometric_gain_percent"))
                if number(gain):
                    stats = paired(item, gain)
                    stats["ci95"] = item.get("ci95_pct", item.get("ci95_gain_percent", stats["ci95"]))
                    yield from self.point(f"{key}/{label}" if label else key,
                                          f"{metric}.gain_pct", stats, data)

    def rows(self, document):
        if isinstance(document, list):
            cells = document
        elif "metric" in document:
            cells = [document]
        else:
            cells = document.get("cells", document.get("contexts", document.get("rows")))
            if cells is None:
                fallback = document.get("context", self.path.parent.name)
                cells = [dict(document, name=document.get("name", fallback))]
        items = cells.items() if isinstance(cells, dict) else enumerate(cells)
        for index, cell in items:
            if not isinstance(cell, dict):
                continue
            key = index if isinstance(cells, dict) else cell.get("cell", cell.get("name", index))
            if "metric" in cell:
                yield from self.point(key, cell["metric"], cell, cell)
            else:
                yield from self.cell(key, cell)


HEADERS = {"TTFT s": "ttft_s", "Prefill tok/s": "prefill_tok_s", "Decode tok/s": "decode_tok_s",
           "Peak GB": "peak_GB", "Effective GB/s": "effective_GB_s"}
NUM = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
VALUE = re.compile(rf"^({NUM})(?:\s*\[({NUM})\s*[,–-]\s*({NUM})\])?(?:\s*\(\d+/\d+\))?$")


def markdown(text):
    """Select the input-length medians table, excluding per-block ratios and failures."""
    headers = []
    for line in text.splitlines():
        if not line.startswith("|"):
            headers = []
            continue
        fields = [s.strip() for s in line.strip().strip("|").split("|")]
        if not headers:
            headers = fields
            continue
        row = dict(zip(headers, fields))
        if not row.get("Input", "").isdigit() or not row.get("Row"):
            continue
        metrics = {}
        for title, metric in HEADERS.items():
            value = VALUE.fullmatch(row.get(title, ""))
            if value:
                stats = {"median": float(value[1])}
                if value[2]:
                    stats["range"] = [float(value[2]), float(value[3])]
                metrics[metric] = stats
        yield dict(name=row["Row"].split(" (")[0], length=int(row["Input"]), metrics=metrics)


def measurements(path, defaults, budget):
    if path.suffix == ".jsonl":
        campaign = Campaign(path, {}, defaults, budget)
        for line in budget.lines(path):
            if line.strip():
                yield from campaign.rows([json.loads(line)])
        return
    if path.suffix == ".md":
        document = {"cells": markdown(budget.read(path).decode("utf-8"))}
    else:
        document = json.loads(budget.read(path))
    if not isinstance(document, (list, dict)):
        raise ValueError(f"expected a summary object or table in {path}")
    yield from Campaign(path, as_dict(document), defaults, budget).rows(document)


def collect(path, defaults):
    return list(measurements(path, defaults, InputBudget(16)))


def value(row):
    return row["median"] if row["median"] is not None else row["estimate"]


def day_series(row):
    return row["date"], row["metric"], row["model"], row["cell"]


def mark_regressions(rows):
    previous = {}
    for group_key, group in groupby(rows, day_series):
        points = list(group)
        key = group_key[1:]
        baseline = previous.get(key)
        for row in points:
            row["regression"] = bool(baseline is not None and row["ci"]
                                     and row["ci"][1] < baseline)
        # Compare with every observation on the preceding measured day.
        # One missing interval makes that baseline inconclusive.
        previous[key] = (min(p["ci"][0] for p in points)
                         if all(p["ci"] for p in points) else None)


def history(paths, defaults):
    unique = {}
    budget = InputBudget(16)
    count = 0
    for path in paths:
        before = count
        try:
            for row in measurements(path, defaults, budget):
                count += 1
                if count > MAX_ROWS:
                    raise LimitExceeded(f"more than {MAX_ROWS} measurements")
                key = json.dumps(row, sort_keys=True, allow_nan=False)
                if len(key) > 4096:
                    raise LimitExceeded("measurement exceeds 4096 JSON characters")
                unique[key] = row
        except (ValueError, TypeError, OSError, OverflowError) as error:
            raise ValueError(f"{path}: {error}") from error
        if count == before:
            print(f"No supported measurements in {path}", file=sys.stderr)
    rows = [unique[k] for k in sorted(unique, key=lambda k: (day_series(unique[k]), k))]
    mark_regressions(rows)
    return rows


def fmt(n):
    return f"{n:.5g}"


def chart(metric, rows):
    """Plot separate model/cell series with a calendar x axis and exact-value table."""
    series = defaultdict(list)
    days = sorted({row["date"] for row in rows})
    values = []
    for row in rows:
        series[row["model"], row["cell"]].append(row)
        values.extend([value(row), *(row["ci"] or row.get("range", []))])
    low, high = min(values), max(values)
    pad = (high - low) * 0.08 or max(abs(high) * 0.05, 0.01)
    low, high = low - pad, high + pad
    if not math.isfinite(high - low) or high <= low:
        raise ValueError("metric exceeds chart range")
    start, stop = [date.fromisoformat(d).toordinal() for d in (days[0], days[-1])]

    def x(day):
        if start == stop:
            return 291
        return 84 + 414 * (date.fromisoformat(day).toordinal() - start) / (stop - start)

    def y(n):
        return 187 - 164 * ((n - low) / (high - low))

    title = escape(metric)
    svg = [f'<svg viewBox="0 0 530 228" role="img" aria-label="{title} over time">']
    for i in range(5):
        tick = low + (high - low) * (i / 4)
        pos = y(tick)
        svg.append(f'<path d="M75 {pos:.2f}H510" stroke="#d8e1e6"/>'
                   f'<text x="68" y="{pos + 4:.2f}" text-anchor="end">{fmt(tick)}</text>')
    for i in sorted({0, len(days) - 1}):
        day = days[i]
        label = f"{day} · cells in table order" if len(days) == 1 and len(series) > 1 else day
        svg.append(f'<text x="{x(day):.2f}" y="214" text-anchor="middle">{label}</text>')

    table = []
    for index, ((model, cell), points) in enumerate(sorted(series.items())):
        color = f"hsl({(index * 137) % 360},62%,34%)"
        # Single-day imports often have dozens of cells and no time series yet.
        # Spread them across the panel in table order instead of hiding ties.
        offset = 414 * (index / (len(series) - 1) - 0.5) if start == stop and len(series) > 1 else 0
        coords = " ".join(f'{x(p["date"]) + offset:.2f},{y(value(p)):.2f}' for p in points)
        svg.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="1.7"/>')
        for p in points:
            cx, cy = x(p["date"]) + offset, y(value(p))
            interval = p["ci"] or p.get("range")
            limits = "—"
            if interval:
                a, b = interval
                kind = "CI" if p["ci"] else "range"
                limits = f"{kind} [{fmt(a)}, {fmt(b)}]"
                dash = "" if p["ci"] else ' stroke-dasharray="3 2"'
                svg.append(f'<path d="M{cx:.2f} {y(a):.2f}V{y(b):.2f}" stroke="{color}"{dash}/>')
            text = escape(f'{model} · {cell} · {p["date"]} · {fmt(value(p))} · {limits} · {p["commit"] or "unknown"}')
            if p["regression"]:
                shape = f'<path fill="#ba2435" d="M{cx - 6:.2f} {cy - 5:.2f}h12l-6 11z"/>'
            else:
                shape = f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="3.6" fill="{color}"/>'
            svg.append(f'<g><title>{text}</title>{shape}</g>')
            flag = '<strong>▼ CI drop</strong>' if p["regression"] else ""
            table.append(f'<tr><td style="border-left:4px solid {color}">{escape(model)} · {escape(cell)}</td>'
                         f'<td>{p["date"]}<br>{escape(str(p["commit"] or "unknown"))}</td>'
                         f'<td>{fmt(value(p))} {flag}</td><td>{limits}</td></tr>')
    svg.append("</svg>")
    count = sum(p["regression"] for p in rows)
    badge = f'<strong>▼ {count} CI drop{"s" if count != 1 else ""}</strong>' if count else ""
    return (f'<section><h2>{title} {badge}</h2>{"".join(svg)}<details>'
            f'<summary>{len(rows)} measurements across {len(series)} series</summary>'
            '<table><thead><tr><th>Model · cell</th><th>Date and commit</th><th>Value</th>'
            f'<th>Interval</th></tr></thead><tbody>{"".join(table)}</tbody></table></details></section>')


def sections(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["metric"]].append(row)
    yield """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Campaign performance history</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;padding:2rem;max-width:1500px;color:#193044;background:#f3f6f7;
font:15px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
h1,h2{line-height:1.2}h2{font-size:1.15rem;overflow-wrap:anywhere}p{max-width:80ch}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,480px),1fr));gap:1rem;align-items:start}
section{min-width:0;background:white;border:1px solid #d8e1e6;border-radius:8px;padding:1rem}
svg{display:block;width:100%;font-size:12px;fill:#415565}strong{color:#ae1931;font-size:.86rem}
summary{cursor:pointer;color:#125670}table{width:100%;font-size:.82rem;text-align:left;border-collapse:collapse}
th,td{padding:.35rem;border-bottom:1px solid #d8e1e6;overflow-wrap:anywhere}
</style><body><h1>Campaign performance history</h1>
<p>Each line follows one model and cell. Points show medians or the reported paired estimate
for ratios, speedups and gains. Solid bars show confidence intervals. Dashed bars show observed ranges.</p>
<p><strong>▼ CI drop</strong> marks an interval entirely below all intervals on the previous
measured day for the series. A missing interval on that day prevents comparison.
For metrics such as latency, a lower value can be an improvement.</p><main>"""
    for metric in sorted(groups):
        yield chart(metric, groups[metric])
    yield "</main></body></html>\n"


def report(rows):
    return "".join(sections(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", help="campaign directories, summaries, JSONL or globs")
    parser.add_argument("--jsonl", required=True, type=Path)
    parser.add_argument("--html", required=True, type=Path)
    parser.add_argument("--commit", help="fallback revision")
    parser.add_argument("--model", help="fallback model name")
    parser.add_argument("--date", help="fallback date (YYYY-MM-DD)")
    args = parser.parse_args()
    try:
        paths = list(inputs(args.inputs))
        sources = (source for path in paths for source in (path, *sidecars(path)) if source.is_file())
        check_outputs(sources, args.jsonl, args.html)
        rows = history(paths, args)
        if not rows:
            parser.error("no supported campaign results")
        with atomic_outputs(args.jsonl, args.html) as (lines, html):
            for row in rows:
                json.dump(row, lines, allow_nan=False, sort_keys=True)
                lines.write("\n")
            html.writelines(sections(rows))
    except (LimitExceeded, ValueError, OSError, TypeError, OverflowError, RecursionError) as error:
        parser.exit(1, f"History collection failed: {error}\n")


if __name__ == "__main__":
    main()
