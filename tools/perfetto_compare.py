#!/usr/bin/env python3
"""Compare matched Flash-Next decode buffers. All input timestamps are in µs."""

import argparse
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import accumulate
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dispatch_report import DISPATCH, add_options, baselines, check_dispatches, report_exact
from perf_io import atomic_outputs, check_outputs, InputBudget, LimitExceeded

HOST = ("encode", "wait", "submit")
SECTION = "GPU section"
SUMMARY = "GPU section totals"
MEASURED = {"AR step", "MTP draft", "MTP verify", "target verify"}
PATHS = ("encode", "moe", "matmul", "topk", "attention", "ple", "delta", "hc")


def workload_key(key):
    return key in ("model", "prompt") or key.startswith(("model_", "prompt_"))


def workload(obj):
    return {k: v for k, v in obj.items() if workload_key(k)}


def end(event):
    return event["ts"] + event.get("dur", 0)


def section_key(event):
    layer = event["args"]["layer"]
    return event["name"] + ("" if layer is None else f" [L{layer}]")


@dataclass
class Times:
    # Microseconds within one step. Add these only across disjoint steps.
    union: float = 0.
    exclusive: float = 0.
    summed: float = 0.
    launches: int = 0

    def add(self, row):
        self.union += row.union
        self.exclusive += row.exclusive
        self.summed += row.summed
        self.launches += row.launches


def measure(intervals):
    """Sweep (event, group, launches) triples. Nested passes share a group."""
    rows, total, edges = defaultdict(Times), Times(), []
    for e, name, launches in intervals:
        for row in (rows[name], total):
            row.summed += e["dur"]
            row.launches += launches
        edges.extend(((e["ts"], 1, name), (end(e), -1, name)))
    active = {}
    previous = 0
    for time, change, name in sorted(edges):
        span = time - previous
        if active:
            total.union += span
            if len(active) == 1:
                rows[next(iter(active))].exclusive += span
                total.exclusive += span
        count, start = active.get(name, (0, time))
        if count + change:
            active[name] = count + change, start
        else:
            rows[name].union += time - start
            del active[name]
        previous = time
    return rows, total


@dataclass
class Step:
    parent: dict
    sections: list = field(default_factory=list)
    dispatches: list = field(default_factory=list)
    host: list = field(default_factory=list)
    gpu: list = field(default_factory=list)
    times: dict = field(default_factory=dict)
    kinds: dict = field(default_factory=dict)
    total: Times = field(default_factory=Times)
    kernels: list = field(default_factory=list)

    def width(self):
        # The host and GPU clocks have unrelated epochs.
        return max([end(e) - self.parent["ts"] for e in [self.parent, *self.gpu]] +
                   ([max(map(end, self.host)) - self.host[0]["ts"]] if self.host else []))


def check_step(step, path):
    summaries = [e for e in step.gpu if e["name"] == SUMMARY]
    error = ValueError(f"{path}: empty, incomplete, invalid, truncated or clipped GPU section step")
    if len(summaries) != 1 or not step.sections:
        raise error
    summary = summaries[0]
    info = summary["args"]
    if (summary["ph"] != "i" or summary["ts"] != step.parent["ts"]
            or summary.get("cat") != step.parent["name"] or info.get("truncated") is not False):
        raise error
    split = info["sampling_mode"] == "dispatch"
    if split:
        check_dispatches(step, info, error)
    elif step.dispatches:
        raise error
    pairs = len(step.dispatches if split else step.sections)
    for key, count in (("expected", pairs), ("emitted", pairs),
                       ("invalid", 0), ("clipped", 0), ("outside_buffer", 0), ("dropped", 0),
                       ("unresolved", 0)):
        value = info.get(key, 0 if key in ("outside_buffer", "dropped", "unresolved") else None)
        if type(value) is not int or value != count:
            raise error
    if any(e["ph"] != "X" for e in step.sections):
        raise error
    totals, all_sections = measure((e, e["name"], e["args"]["launches"]) for e in step.sections)
    if totals.keys() != info.get("totals", {}).keys():
        raise error

    def check_time(value, us):
        # Chrome timestamps are absolute microseconds rounded to doubles.
        if type(value) not in (int, float) or not math.isclose(
                value, us / 1000, rel_tol=1e-10, abs_tol=1e-8):
            raise error

    def check_row(expected, row):
        if type(expected.get("launches")) is not int or expected["launches"] != row.launches:
            raise error
        if "ms" in expected and "all" not in info:
            # Older captures stored only the sum. Recompute all savings.
            check_time(expected["ms"], row.summed)
        else:
            check_time(expected.get("sum_ms"), row.summed)
            check_time(expected.get("union_ms"), row.union)
            check_time(expected.get("exclusive_ms"), row.exclusive)

    for name, row in totals.items():
        check_row(info["totals"][name], row)
    if "all" in info:
        check_row(info["all"], all_sections)
    if "untracked_ms" in info:
        check_time(info["untracked_ms"], step.parent["dur"] - all_sections.union)


class Trace:
    def __init__(self, path, label, skip, doc=None):
        self.label = label or path.name
        if doc is None:
            doc = json.loads(InputBudget(128).read(path))
        events = doc["traceEvents"]
        self.meta = {}

        def merge(values):
            for key, value in values.items():
                if key in self.meta and self.meta[key] != value:
                    raise ValueError(f"{path}: conflicting model/prompt metadata ({key})")
                self.meta[key] = value

        merge(workload(doc))
        merge(workload(doc.get("metadata", {})))
        self.accel = None
        self.lanes = {}
        modes = set()
        parents, slices, kernels = [], [], []
        hosts = defaultdict(list)
        for e in events:
            name, cat = e["name"], e.get("cat")
            args = e.get("args", {})
            if name == "accelerations":
                if self.accel is not None:
                    raise ValueError(f"{path}: multiple acceleration snapshots")
                self.accel = e
            merge(workload(e))
            merge(workload(args))
            if e["ph"] in ("M", "i", "I") and workload_key(name):
                fields = [key for key in (name, "value", "name") if key in args]
                for key in fields:
                    merge({name: args[key]})
                if not fields:
                    merge({name: args})
            if name == "GPU section error":
                raise ValueError(f"{path}: missing GPU section measurements")
            if name == "thread_name":
                self.lanes[e["pid"], e["tid"]] = args["name"]
            if e["ph"] != "X" and name != SUMMARY:
                continue
            if not math.isfinite(e["ts"]) or not math.isfinite(end(e)) or (
                    e["ph"] == "X" and (e["dur"] <= 0 or end(e) <= e["ts"])):
                raise ValueError(f"{path}: invalid interval for {name}")
            if cat in (SECTION, DISPATCH, "GPU untracked") or name == SUMMARY:
                slices.append(e)
                if cat != "GPU untracked":
                    modes.add(args["sampling_mode"])
            elif cat == "Metal":
                kernels.append(e)
            elif e["pid"] == 2:
                parents.append(Step(e))
            elif e["pid"] == 1 and cat in HOST:
                hosts[name, cat].append(e)
        if len(modes) != 1 or not modes <= {"dispatch_boundary", "stage_boundary", "dispatch"}:
            raise ValueError(f"{path}: missing or mixed GPU section sampling mode")
        self.mode = modes.pop()
        self.paths = defaultdict(set)

        # Submitting threads have independent GPU epochs. A timestamp alone
        # cannot order buffers across those domains.
        lanes = defaultdict(list)
        for step in sorted(parents, key=lambda s: s.parent["ts"]):
            lanes[step.parent["tid"]].append(step)
        starts = {tid: [s.parent["ts"] for s in lane] for tid, lane in lanes.items()}
        for e in sorted(slices, key=lambda item: item["ts"]):
            if e["pid"] != 2:
                raise ValueError(f"{path}: invalid GPU section lane")
            tid = e["tid"]
            i = bisect_right(starts.get(tid, []), e["ts"]) - 1
            if i < 0 or end(e) > end(lanes[tid][i].parent) + 1e-6:
                raise ValueError(f"{path}: GPU section outside its command buffer")
            step = lanes[tid][i]
            step.gpu.append(e)
            if e.get("cat") == DISPATCH:
                step.dispatches.append(e)
            elif e.get("cat") == SECTION:
                if type(e["args"]["launches"]) is not int or e["args"]["launches"] < 0:
                    raise ValueError(f"{path}: invalid launch count")
                step.sections.append(e)
        # A missing sample must not silently shift all later matches.
        steps = sorted((s for s in parents if s.gpu or s.parent["name"] in MEASURED
                        or s.parent.get("args", {}).get("sections_requested")),
                       key=lambda s: s.parent["ts"])
        if any(end(a.parent) > b.parent["ts"] + 1e-6 for a, b in zip(steps, steps[1:])) or len(
                {s.parent.get("args", {}).get("clock") for s in steps}) > 1:
            raise ValueError(f"{path}: ambiguous overlapping steps or multiple GPU clocks")
        for step in steps:
            check_step(step, path)
        self.steps = steps[skip:]
        if not self.steps:
            raise ValueError(f"{path}: no GPU section steps after skip")
        # Match host spans by stage and occurrence, before discarding warm-up.
        by_name = defaultdict(list)
        for step in steps:
            by_name[step.parent["name"]].append(step)
        for (name, cat), spans in hosts.items():
            if name not in by_name:
                continue
            if len(spans) != len(by_name[name]):
                raise ValueError(f"{path}: incomplete host {cat} spans for {name}")
            for step, span in zip(by_name[name], sorted(spans, key=lambda e: e["ts"])):
                step.host.append(span)
        self.rows = defaultdict(Times)
        self.kinds = defaultdict(Times)
        self.total = Times()
        self.kernels = defaultdict(Times)
        self.host = defaultdict(float)
        for step in self.steps:
            step.host.sort(key=lambda e: e["ts"])
            for e in step.host:
                self.host[e["cat"]] += e["dur"]
            for e in step.sections:
                for key in PATHS:
                    if key in e["args"]:
                        self.paths[section_key(e), key].add(e["args"][key])
        # Instruments alignment is approximate. A crossing interval cannot
        # establish complete coverage, even if its start matches a section.
        times = [s.parent["ts"] for s in self.steps]
        section_starts = [[e["ts"] for e in s.sections] for s in self.steps]
        # A kernel must be exclusive to one section for its whole duration.
        # A nested pass may finish earlier than a pass that started before it.
        latest_ends = [list(accumulate(map(end, s.sections), max)) for s in self.steps]
        counts = [[0] * len(step.sections) for step in self.steps]
        valid = True
        for e in kernels:
            i = bisect_right(times, e["ts"]) - 1
            if i < 0 or e["ts"] >= end(self.steps[i].parent):
                continue
            step = self.steps[i]
            step.gpu.append(e)
            j = bisect_right(section_starts[i], e["ts"]) - 1
            if (j < 0 or end(e) > end(step.sections[j]) + 1e-6
                    or (j > 0 and latest_ends[i][j - 1] > e["ts"] + 1e-6)
                    or (j + 1 < len(step.sections) and end(e) > section_starts[i][j + 1] + 1e-6)
                    or "Compute Command" in e["name"]):
                valid = False
                continue
            counts[i][j] += 1
            key = section_key(step.sections[j])
            step.kernels.append((e, f"{key} / {e['name']}", 1))
        for step in self.steps:
            rows, _ = measure(step.kernels)
            for name, row in rows.items():
                self.kernels[name].add(row)

        # A partial Instruments export can contain plausible intervals for
        # every step while missing a single launch. Require exact coverage.
        self.has_kernels = bool(self.kernels) and valid and all(
            actual == e["args"]["launches"]
            for step, row in zip(self.steps, counts) for e, actual in zip(step.sections, row))

    def switches(self):
        if self.accel is None:
            return {}
        args = self.accel["args"]
        return args.get("switches", {k: v for k, v in args.items()
                                    if k.startswith("SARAGOSSA_") or k == "mtp_depth"
                                    or (isinstance(v, dict) and "source" in v)})


def match_sections(a, b):
    # Fused MoE has no separate shared interval. Compare the same work in
    # both arms, while retaining the original slices in the aligned trace.
    merged = set()
    for x, y in zip(a.steps, b.steps):
        for step in (x, y):
            for e in step.sections:
                if e["name"] == "MoE" and e["args"].get("moe") == "fused3":
                    merged.add(section_key(e))
    aliases = {key.replace("MoE", "shared expert", 1): key for key in merged}
    shared = {section_key(e) for t in (a, b) for s in t.steps for e in s.sections
              if e["name"] == "shared expert"}
    for key in sorted(shared & aliases.keys()):
        print(f"  {aliases[key]} includes shared expert on both sides")
    for arm, t in zip("AB", (a, b)):
        warnings = set()
        for step in t.steps:
            # Relabel before sweeping. Adding even the per-kind unions here
            # would double count concurrent routed and shared phases.
            spans = []
            for e in step.sections:
                key = section_key(e)
                spans.append((e, aliases.get(key, key), e["args"]["launches"]))
            step.times, _ = measure(spans)
            step.kinds, step.total = measure(
                (e, "MoE" if section_key(e) in aliases else e["name"], n) for e, _, n in spans)
            t.total.add(step.total)
            for rows, dest in ((step.times, t.rows), (step.kinds, t.kinds)):
                for key, row in rows.items():
                    dest[key].add(row)
            for key, row in [("all sections", step.total), *step.kinds.items(), *step.times.items()]:
                if row.summed > row.union * 1.10 + 1e-6:
                    warnings.add(key)
        if warnings:
            print(f"warning: {arm} sum exceeds union by more than 10% in at least one step: "
                  + ", ".join(sorted(warnings)))
    for i, (x, y) in enumerate(zip(a.steps, b.steps), 1):
        if x.times.keys() != y.times.keys():
            raise ValueError(f"incomplete or incompatible section coverage at step {i}")


def verify(a, b, allowed, allow_extra):
    sa, sb = a.switches(), b.switches()
    diff = {k for k in sa.keys() | sb.keys() if k not in sa or k not in sb or sa[k] != sb[k]}
    print("switch diff (A -> B)")
    for k in sorted(diff):
        print(f"  {k}  {json.dumps(sa.get(k), sort_keys=True)} -> {json.dumps(sb.get(k), sort_keys=True)}")
    if not diff:
        print("  none" if sa and sb else "  unavailable (missing accelerations metadata)")
    for arm, t in zip("AB", (a, b)):
        args = (t.accel or {}).get("args", {})
        print(f"{arm}  {t.label}  sampling_mode={t.mode}  steps={len(t.steps)}"
              f"  device={args.get('device', '?')}  nax_available={args.get('nax_available', '?')}"
              f"  nax_selected={args.get('nax_selected', '?')}")
    for key in ("device", "native_nax", "nax_available"):
        values = [(t.accel or {}).get("args", {}).get(key) for t in (a, b)]
        if values[0] != values[1]:
            raise ValueError(f"device metadata differs ({key})")
    changed = set()
    for section, key in sorted(a.paths.keys() | b.paths.keys()):
        left, right = (sorted(t.paths.get((section, key), ())) for t in (a, b))
        if left != right:
            changed.add(key)
            print(f"  path {section} {key}: {left} -> {right}")
    if a.mode != b.mode:
        raise ValueError("sampling mode differs")
    if len(a.steps) != len(b.steps):
        raise ValueError("step count after skip differs")
    if a.meta != b.meta:
        raise ValueError("model/prompt metadata differs or is missing on one side")
    if any(x.parent["name"] != y.parent["name"] for x, y in zip(a.steps, b.steps)):
        raise ValueError("decode step kinds differ")
    match_sections(a, b)
    extra = diff - allowed
    if extra and not allow_extra:
        raise ValueError("undeclared switch diff: " + ", ".join(sorted(extra))
                         + " (declare --lever KEY or use --allow-extra-diff)")
    def effective(switch):
        return switch.get("value") if isinstance(switch, dict) else switch

    for key in sorted(allowed):
        if key not in sa or key not in sb or effective(sa[key]) == effective(sb[key]):
            print(f"warning: {key} has no verified effective change")
        observed = {"SARAGOSSA_QWEN4_MOE_DECODE": "moe", "SARAGOSSA_QWEN4_ENCODE_AHEAD": "encode"}
        if key in observed and observed[key] not in changed:
            print(f"warning: {key} has no observed path change")
    print("Stage-boundary splitting is for attribution only. Measure end-to-end gain with cargo xtask abba.")


def section_total_label(mode):
    return "GPU section total (envelopes)" if mode == "dispatch" else "GPU section total"


def report(a, b, untraced=(None, None)):
    n = len(a.steps)
    scale = 1000 * n

    def table(title, left, right, total=False):
        print(f"\n{title:<33} {'A union':>11} {'B union':>11} {'A-B union':>11}"
              f" {'A exclusive':>12} {'B exclusive':>12} {'A-B exclusive':>13}"
              f" {'A sum':>11} {'B sum':>11} {'A launches':>11} {'B launches':>11}")
        rows = [(key, left.get(key, Times()), right.get(key, Times()))
                for key in left.keys() | right.keys()]
        rows.sort(key=lambda r: (r[2].union - r[1].union, r[0]))
        if total:
            rows.append((section_total_label(a.mode), a.total, b.total))
        for name, x, y in rows:
            print(f"{name:<33} {x.union/scale:11.6f} {y.union/scale:11.6f} {(x.union-y.union)/scale:+11.6f}"
                  f" {x.exclusive/scale:12.6f} {y.exclusive/scale:12.6f} {(x.exclusive-y.exclusive)/scale:+13.6f}"
                  f" {x.summed/scale:11.6f} {y.summed/scale:11.6f} {x.launches/n:11.2f} {y.launches/n:11.2f}")

    print("Times in ms/step, savings = A-B. Sums include concurrent passes.")
    if a.mode == "dispatch":
        print("Section envelopes include inter-encoder gaps. Use the exact kernel sum for dispatch time.")
    table("kind", a.kinds, b.kinds, True)
    table("section by layer", a.rows, b.rows)
    print(f"\n{'elapsed ms/step':<33} {'A':>11} {'B':>11} {'A-B':>11}")
    parents = [sum(step.parent["dur"] for step in t.steps) / scale for t in (a, b)]
    for name, (x, y) in (("GPU command buffer", parents),
                         ("GPU untracked", [max(0., p - t.total.union / scale)
                                            for p, t in zip(parents, (a, b))])):
        if a.mode == "dispatch" and name == "GPU untracked":
            continue
        print(f"{name:<33} {x:11.6f} {y:11.6f} {x-y:+11.6f}")
    for lane in (*HOST, "total"):
        def host_ms(t):
            us = sum(t.host.values()) if lane == "total" and t.host else t.host.get(lane)
            return us / (1000 * n) if us is not None else None
        x, y = host_ms(a), host_ms(b)
        pair = [f"{v:11.6f}" if v is not None else f"{'n/a':>11}" for v in (x, y)]
        comparable = x is not None and y is not None and (lane != "total" or a.host.keys() == b.host.keys())
        saving = f"{x-y:+11.6f}" if comparable else f"{'n/a':>11}"
        print(f"{'host ' + lane:<33} {' '.join(pair)} {saving}")
    if a.mode == "dispatch" or any(ms is not None for ms in untraced):
        report_exact([a, b], untraced)
    elif a.has_kernels and b.has_kernels:
        table("Metal by start (approximate)", a.kernels, b.kernels)
    else:
        print("\nMetal deltas unavailable (missing or incomplete matched kernel coverage)")
        if a.has_kernels or b.has_kernels:
            arm, rows = ("A", a.kernels) if a.has_kernels else ("B", b.kernels)
            print(f"Metal by start (approximate, {arm} only)    union ms/step    launches/step")
            for name, row in sorted(rows.items(), key=lambda item: -item[1].union):
                print(f"{name:<40} {row.union / scale:11.6f} {row.launches / n:16.2f}")


def aligned(a, b):
    lanes = {}
    for pid, t in enumerate((a, b), 1):
        yield dict(ph="M", name="process_name", pid=pid, tid=0, args={"name": t.label})
        if t.accel:
            yield dict(t.accel, pid=pid, tid=0, ts=0)
    yield dict(ph="M", name="process_name", pid=3, tid=0, args={"name": "A-B section savings (ms)"})
    offset = 0.
    previous = set()
    for x, y in zip(a.steps, b.steps):
        for pid, t, step in ((1, a, x), (2, b, y)):
            for e in [step.parent, *step.gpu, *step.host]:
                lane = e["pid"], e["tid"]
                key = pid, lane
                if key not in lanes:
                    lanes[key] = len(lanes) + 1
                    label = t.lanes.get(lane, e.get("cat", e["name"]))
                    yield dict(ph="M", name="thread_name", pid=pid, tid=lanes[key], args={"name": label})
                origin = step.host[0]["ts"] if e["pid"] == 1 else step.parent["ts"]
                yield dict(e, pid=pid, tid=lanes[key], ts=offset + (e["ts"] - origin))
        def counters(step):
            return {**step.times, **{f"kind / {k}": v for k, v in step.kinds.items()},
                    section_total_label(a.mode): step.total}
        left, right = counters(x), counters(y)
        current = left.keys() | right.keys()
        for key in sorted(current | previous):
            u, v = left.get(key, Times()), right.get(key, Times())
            yield dict(ph="C", pid=3, tid=0, name=key, ts=offset,
                       args={"union_ms": (u.union - v.union) / 1000,
                             "exclusive_ms": (u.exclusive - v.exclusive) / 1000})
        previous = current
        offset += max(x.width(), y.width()) + 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    parser.add_argument("--label-a")
    parser.add_argument("--label-b")
    parser.add_argument("--skip", type=int, default=0, help="discard N leading decode buffers")
    parser.add_argument("--lever", action="append", default=[], help="allowed switch key (repeatable)")
    parser.add_argument("--allow-extra-diff", action="store_true")
    parser.add_argument("--out", type=Path, help="write aligned Perfetto JSON")
    add_options(parser, compare=True)
    args = parser.parse_args()
    if args.skip < 0:
        parser.error("--skip must be nonnegative")
    try:
        if args.out:
            check_outputs([args.a, args.b] + ([args.abba] if args.abba else []), args.out)
        a = Trace(args.a, args.label_a, args.skip)
        b = Trace(args.b, args.label_b, args.skip)
        verify(a, b, set(args.lever), args.allow_extra_diff)
        if args.abba and any(s.parent["name"] != "AR step" for s in a.steps):
            raise ValueError("an AR decode ABBA requires AR-only traces")
        report(a, b, baselines(args, compare=True))
        if args.out:
            with atomic_outputs(args.out) as (stream,):
                stream.write('{"traceEvents":[')
                for i, event in enumerate(aligned(a, b)):
                    if i:
                        stream.write(",")
                    json.dump(event, stream, allow_nan=False, separators=(",", ":"))
                stream.write("]}\n")
    except (OSError, ValueError, LimitExceeded, KeyError, TypeError, AttributeError, OverflowError) as error:
        parser.error(f"cannot compare traces: {error}")


if __name__ == "__main__":
    main()
