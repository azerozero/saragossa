"""Accounting for calibrated GPU dispatches. Times in Chrome files are µs."""

from collections import defaultdict
import json
import math
from pathlib import Path

from perf_io import InputBudget
from xctrace_decode import family

DISPATCH = "GPU dispatch"


def check_dispatches(step, info, error):
    """Match by reservation order, even when adjacent section envelopes overlap."""
    kernels = sorted(step.dispatches, key=lambda e: e["args"]["dispatch_index"])
    groups = sorted(step.sections, key=lambda e: e["args"]["section_index"])
    if (not kernels or type(info.get("sections")) is not int or info["sections"] != len(groups)
            or any(e.get("cat") == "GPU untracked" for e in step.gpu)):
        raise error
    index = 0
    for i, section in enumerate(groups):
        args = section["args"]
        if (type(args["section_index"]) is not int or args["section_index"] != i
                or not 0 < args["launches"] <= len(kernels) - index):
            raise error
        children = kernels[index:index + args["launches"]]
        for kernel in children:
            a = kernel["args"]
            if (not isinstance(kernel["name"], str) or not kernel["name"].strip()
                    or type(a["dispatch_index"]) is not int or a["dispatch_index"] != index
                    or type(a["section_index"]) is not int or a["section_index"] != i
                    or a["section"] != section["name"] or a["layer"] != args["layer"]
                    or type(a["launches"]) is not int or a["launches"] != 1):
                raise error
            index += 1
        if (abs(min(k["ts"] for k in children) - section["ts"]) > 1e-6 or
                abs(max(k["ts"] + k["dur"] for k in children)
                    - (section["ts"] + section["dur"])) > 1e-6):
            raise error
    if index != len(kernels):
        raise error


def add_options(parser, *, compare=False):
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--untraced-ms", type=float, action="append",
                       help="untraced milliseconds per step" + (" (repeat for B)" if compare else ""))
    group.add_argument("--abba", type=Path, help="passed xtask AR decode results.json")
    parser.add_argument("--abba-len", type=int, help="prompt length for a multi-length ABBA")
    if not compare:
        parser.add_argument("--abba-arm", choices=("A", "B"), help="untraced ABBA arm")


def baselines(args, *, compare=False):
    if not args.abba:
        if args.abba_len is not None or getattr(args, "abba_arm", None):
            raise ValueError("--abba-len and --abba-arm require --abba")
        values = args.untraced_ms or [None]
        if len(values) > (2 if compare else 1):
            raise ValueError("specify one untraced time per trace")
        if compare and len(values) == 1:
            values = values * 2
    else:
        doc = json.loads(InputBudget(64).read(args.abba))
        tests = doc["options"]["tests"]
        if (doc["status"] != "passed" or len(tests) != 1
                or tests[0].split("::")[-1] not in ("qwen4_decode_ar_abba", "moe_decode_ar_abba")):
            raise ValueError("expected passed xtask AR decode results")
        cells = doc["cells"]
        length = str(args.abba_len) if args.abba_len else next(iter(cells), None)
        if length not in cells or (len(cells) != 1 and not args.abba_len) or args.abba_len == 0:
            raise ValueError("select a valid --abba-len")
        if not compare and not args.abba_arm:
            raise ValueError("select --abba-arm A or B")
        values = []
        for arm in ("AB" if compare else args.abba_arm):
            # The summary median covers the whole timed request. Its divisor
            # comes from scored takes only, never from the traced token count.
            counts = set()
            for take in cells[length]["takes"]:
                slot = take["position"]
                if slot["arm"] == arm and slot["warm"] is False:
                    d = take["dispatch"]
                    n = d.get("decode_tokens", d.get("tokens"))
                    ns = take.get("decode_ns", d.get("decode_ns"))
                    if type(n) is not int or n <= 0 or type(ns) is not int or ns <= 0:
                        raise ValueError("invalid scored AR take")
                    counts.add(n)
            if len(counts) != 1:
                raise ValueError("missing or inconsistent AR token count")
            median = doc["summary"][length][arm.lower()]["median_ns"]
            if type(median) not in (int, float):
                raise ValueError("invalid untraced AR median")
            values.append(median / counts.pop() / 1e6)
    if any(v is not None and (not math.isfinite(v) or v <= 0) for v in values):
        raise ValueError("expected positive finite untraced milliseconds")
    return values


def report_exact(traces, untraced, top=None):
    if any(t.mode != "dispatch" for t in traces):
        if any(ms is not None for ms in untraced):
            raise ValueError("overhead by difference requires a complete dispatch capture")
        return
    n = len(traces[0].steps)
    totals = []
    for t in traces:
        rows = defaultdict(list)
        for step in t.steps:
            for kernel in step.dispatches:
                rows[family(kernel["name"])].append(kernel["dur"])
        totals.append({k: (math.fsum(v) / (1000 * n), len(v)) for k, v in rows.items()})
    print(f"Exact GPU timings over {n} steps. Splitting removes overlap and adds encoder cost.")
    labels = ("A ", "B ") if len(traces) == 2 else ("",)
    print("  ".join(f"{label}exact ms/step  dispatches  count/step" for label in labels)
          + ("  A-B ms/step" if len(traces) == 2 else "") + "  kernel family")
    keys = set().union(*(t.keys() for t in totals))
    for key in sorted(keys, key=lambda k: (-max(t.get(k, (0, 0))[0] for t in totals), k))[:top]:
        cells = [t.get(key, (0., 0)) for t in totals]
        delta = f"  {cells[0][0] - cells[1][0]:+11.6f}" if len(cells) == 2 else ""
        print("  ".join(f"{ms:15.6f}  {count:10d}  {count/n:10.2f}" for ms, count in cells)
              + delta + "  " + key)
    for label, t, ms in zip(labels, totals, untraced):
        total = math.fsum(v for v, _ in t.values())
        count = sum(c for _, c in t.values())
        print(f"{label}exact kernel sum {total:.6f} ms/step, {count} dispatches ({count/n:.2f}/step)")
        if ms is not None:
            print(f"{label}overhead by difference: {ms:.6f} - {total:.6f} = {ms-total:+.6f} ms/step")
