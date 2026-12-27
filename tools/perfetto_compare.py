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
class Step:
    parent: dict
    sections: list = field(default_factory=list)
    host: list = field(default_factory=list)
    gpu: list = field(default_factory=list)
    times: dict = field(default_factory=lambda: defaultdict(float))
    overlap: bool = False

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
    for key, count in (("expected", len(step.sections)), ("emitted", len(step.sections)),
                       ("invalid", 0), ("clipped", 0), ("outside_buffer", 0), ("dropped", 0)):
        value = info.get(key, 0 if key in ("outside_buffer", "dropped") else None)
        if type(value) is not int or value != count:
            raise error
    totals = defaultdict(lambda: [0., 0])
    previous = step.parent["ts"]
    for e in step.sections:
        if e["ph"] != "X":
            raise error
        if e["ts"] + 1e-6 < previous:
            # Separate compute passes can overlap, including routed and shared
            # experts. Dispatch samples use barriers inside a single encoder.
            if info["sampling_mode"] != "stage_boundary":
                raise error
            step.overlap = True
        previous = max(previous, end(e))
        row = totals[e["name"]]
        row[0] += e["dur"] / 1000
        row[1] += e["args"]["launches"]
    if totals.keys() != info.get("totals", {}).keys():
        raise error
    for name, (ms, count) in totals.items():
        expected = info["totals"][name]
        if (type(expected.get("launches")) is not int or expected["launches"] != count
                or type(expected.get("ms")) not in (int, float)
                or not math.isclose(ms, expected["ms"], rel_tol=1e-10, abs_tol=1e-12)):
            raise error


class Trace:
    def __init__(self, path, label, skip):
        self.label = label or path.name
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
                    e["ph"] == "X" and e["dur"] <= 0):
                raise ValueError(f"{path}: invalid interval for {name}")
            if cat == SECTION or name == SUMMARY:
                slices.append(e)
                modes.add(args["sampling_mode"])
            elif cat == "Metal":
                kernels.append(e)
            elif e["pid"] == 2:
                parents.append(Step(e))
            elif e["pid"] == 1 and cat in HOST:
                hosts[name, cat].append(e)
        if len(modes) != 1 or not modes <= {"dispatch_boundary", "stage_boundary"}:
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
            if e["name"] != SUMMARY:
                if type(e["args"]["launches"]) is not int or e["args"]["launches"] < 0:
                    raise ValueError(f"{path}: invalid launch count")
                step.sections.append(e)
                step.times[section_key(e)] += e["dur"] / 1000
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
        self.rows = defaultdict(lambda: [0., 0])
        self.kernels = defaultdict(lambda: [0., 0])
        self.host = defaultdict(float)
        for step in self.steps:
            step.host.sort(key=lambda e: e["ts"])
            for e in step.host:
                self.host[e["cat"]] += e["dur"]
            for e in step.sections:
                for key in PATHS:
                    if key in e["args"]:
                        self.paths[section_key(e), key].add(e["args"][key])
                row = self.rows[section_key(e)]
                row[0] += e["dur"]
                row[1] += e["args"]["launches"]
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
            row = self.kernels[f"{key} / {e['name']}"]
            row[0] += e["dur"]
            row[1] += 1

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
    for key in sorted(merged):
        shared = key.replace("MoE", "shared expert", 1)
        if not any(shared in t.rows for t in (a, b)):
            continue
        print(f"  {key} includes shared expert on both sides")
        for t in (a, b):
            if shared in t.rows:
                us, launches = t.rows.pop(shared)
                t.rows[key][0] += us
                t.rows[key][1] += launches
            for step in t.steps:
                if shared in step.times:
                    step.times[key] += step.times.pop(shared)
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
    if any(step.overlap for t in (a, b) for step in t.steps):
        print("Stage intervals overlap. Section sums count concurrent time in each pass.")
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


def report(a, b):
    n = len(a.steps)
    delta = (sum(r[0] for r in a.rows.values()) - sum(r[0] for r in b.rows.values())) / (1000 * n)

    def table(title, left, right, total=False):
        print(f"\n{title:<33} {'A ms/step':>11} {'B ms/step':>11} {'A-B ms':>11}"
              f" {'A launches/step':>16} {'B launches/step':>16} {'share':>9}")
        rows = []
        for name in left.keys() | right.keys():
            x, u = left.get(name, (0, 0))
            y, v = right.get(name, (0, 0))
            rows.append((name, x / (1000 * n), y / (1000 * n), u / n, v / n))
        rows.sort(key=lambda r: (r[2] - r[1], r[0]))
        if total:
            rows.append(("GPU section total", *(sum(c) for c in zip(*(r[1:] for r in rows)))))
        for name, x, y, u, v in rows:
            share = f"{100 * (x-y) / delta:.1f}%" if abs(delta) > 1e-12 else "n/a"
            print(f"{name:<33} {x:11.6f} {y:11.6f} {x-y:+11.6f} {u:16.2f} {v:16.2f} {share:>9}")

    table("section (saving = A-B)", a.rows, b.rows, True)
    for lane in (*HOST, "total"):
        def host_ms(t):
            us = sum(t.host.values()) if lane == "total" and t.host else t.host.get(lane)
            return us / (1000 * n) if us is not None else None
        x, y = host_ms(a), host_ms(b)
        pair = [f"{v:11.6f}" if v is not None else f"{'n/a':>11}" for v in (x, y)]
        comparable = x is not None and y is not None and (lane != "total" or a.host.keys() == b.host.keys())
        saving = f"{x-y:+11.6f}" if comparable else f"{'n/a':>11}"
        print(f"{'host ' + lane:<33} {' '.join(pair)} {saving}")
    if a.has_kernels and b.has_kernels:
        table("Metal by start (approximate)", a.kernels, b.kernels)
    else:
        print("\nMetal deltas unavailable (missing or incomplete matched kernel coverage)")
        if a.has_kernels or b.has_kernels:
            arm, rows = ("A", a.kernels) if a.has_kernels else ("B", b.kernels)
            print(f"Metal by start (approximate, {arm} only)    ms/step    launches/step")
            for name, (us, count) in sorted(rows.items(), key=lambda item: -item[1][0]):
                print(f"{name:<40} {us / (1000 * n):11.6f} {count / n:16.2f}")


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
        current = x.times.keys() | y.times.keys()
        for key in sorted(current | previous):
            yield dict(ph="C", pid=3, tid=0, name=key, ts=offset,
                       args={"ms": x.times.get(key, 0.) - y.times.get(key, 0.)})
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
    args = parser.parse_args()
    if args.skip < 0:
        parser.error("--skip must be nonnegative")
    try:
        if args.out:
            check_outputs([args.a, args.b], args.out)
        a = Trace(args.a, args.label_a, args.skip)
        b = Trace(args.b, args.label_b, args.skip)
        verify(a, b, set(args.lever), args.allow_extra_diff)
        report(a, b)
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
