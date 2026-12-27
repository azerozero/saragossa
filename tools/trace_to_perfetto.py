#!/usr/bin/env python3
"""Convert Flash-Next logs to Chrome Trace JSON, without inferring timestamps."""

import argparse
from collections import defaultdict
import heapq
import json
import math
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from perf_io import atomic_outputs, check_outputs, InputBudget, LimitExceeded

MAX_SPANS = 100_000
ENDPOINTS = {"begin_ns", "start_ns", "end_ns", "gpu_start_ns", "gpu_end_ns", "begin", "end"}
PAIRS = (("begin_ns", "end_ns"), ("start_ns", "end_ns"), ("gpu_start_ns", "gpu_end_ns"),
         ("begin", "end"))


def number(value):
    return type(value) in (float, int) and math.isfinite(value)


class Trace:
    def __init__(self, output=None):
        self.output = output
        self.count = 0
        self.started = False
        self.events = []
        self.tracks = {}
        self.totals = defaultdict(float)
        self.intervals = defaultdict(list)

    def reserve(self):
        if self.count >= MAX_SPANS:
            raise LimitExceeded(f"more than {MAX_SPANS} spans")
        self.count += 1

    def emit(self, event):
        if self.output is None:
            self.events.append(event)
        else:
            encoded = json.dumps(event, allow_nan=False)
            if self.started:
                self.output.write(",")
            self.output.write(encoded)
            self.started = True

    def event(self, pid, clock, lane, name, ts, dur, args, slot=0):
        key = pid, clock, lane, slot
        if key not in self.tracks:
            tid = self.tracks[key] = len(self.tracks) + 1
            label = f"{lane} #{slot + 1}" if slot else lane
            self.emit(dict(ph="M", name="thread_name", pid=pid, tid=tid,
                           args={"name": f"{label} [{clock}]"}))
        self.emit(dict(ph="X", pid=pid, tid=self.tracks[key], cat=lane,
                       name=name, ts=ts, dur=dur, args=dict(args, clock=clock)))

    def total(self, pid, lane, ns, line, **details):
        if not number(ns) or ns <= 0:
            return
        # Each field has its own ruler. Fields can be nested or overlap.
        self.reserve()
        cursor = self.totals[pid, lane]
        if not math.isfinite(cursor + ns / 1000):
            raise LimitExceeded("duration track exceeds numeric range")
        self.event(pid, "duration only", lane, lane, cursor, ns / 1000,
                   dict(details, line=line, synthetic=True))
        self.totals[pid, lane] += ns / 1000

    def interval(self, pid, item, line, parent=None):
        if isinstance(item, list) and len(item) == 2:
            item = dict(begin_ns=item[0], end_ns=item[1])
        if not isinstance(item, dict):
            return
        # Never borrow an endpoint from a parent or another timestamp family.
        fields = ENDPOINTS.intersection(item)
        pair = next((p for p in PAIRS if fields == set(p)), None)
        if not pair:
            return
        start, end = (item[key] for key in pair)
        if not (number(start) and number(end) and 0 <= start < end < 2**64 - 1):
            return
        gpu = pair[0] == "gpu_start_ns"
        default = "Metal GPUStartTime" if gpu else "GPU counter ns"
        parent = parent or {}
        clock = item.get("clock", parent.get("clock", default))
        if (not isinstance(clock, str) or not clock.strip() or clock == "duration only"
                or ("clock" in parent and clock != parent["clock"])
                or (gpu and clock != "Metal GPUStartTime")
                or (not start and "gpu" in clock.lower())):
            return
        meta = {key: item.get(key, parent.get(key)) for key in ("stage", "name", "label", "track", "brick")
                if key in item or key in parent}
        name = meta.get("stage", meta.get("name", meta.get("label", "interval")))
        lane = meta.get("track", meta.get("brick", name))
        if not all(isinstance(value, (str, int)) for value in (name, lane)):
            return
        name, lane = str(name), str(lane)
        if max(map(len, (name, lane, clock))) > 1024:
            raise LimitExceeded("interval label exceeds 1024 characters")
        self.reserve()
        self.intervals[pid, clock].append((start, end, lane, name, line))

    def dump(self, pid, data, line):
        parent = data if isinstance(data, dict) and "intervals" in data else None
        items = parent["intervals"] if parent is not None else data
        if isinstance(items, list) and not (len(items) == 2 and all(map(number, items))):
            for item in items:
                self.interval(pid, item, line, parent)
        else:
            self.interval(pid, items, line, parent)

    def record(self, pid, source, data, line):
        record = data.get("record", data)
        for key, ns in record.get("host_ns", {}).items():
            self.total(pid, f"{source} host {key}", ns, line)
        for key, ns in record.get("counts", {}).items():
            if key.endswith("_gpu_ns"):
                self.total(pid, f"{source} {key}", ns, line)
        self.dump(pid, record, line)
        for index, item in enumerate(record.get("gpu", [])):
            self.dump(pid, item, line)
            if isinstance(item, dict) and not item.get("invalid"):
                for key in ("span_ns", "union_ns"):
                    self.total(pid, f"{source} GPU {key}", item.get(key), line, step=index)

    def read(self, lines, pid=1):
        for line, text in enumerate(lines, 1):
            try:
                self.parse_line(pid, text, line)
            except (ValueError, TypeError, AttributeError, OverflowError) as error:
                print(f"input {pid}, line {line}: skipping malformed record ({error})", file=sys.stderr)

    def parse_line(self, pid, text, line):
        if text.lstrip().startswith(("{", "[")):
            try:
                data = json.loads(text)
            except json.JSONDecodeError:
                pass  # Some loggers prefix profile lines with [timestamp].
            else:
                if isinstance(data, dict) and ("record" in data or "host_ns" in data):
                    self.record(pid, "record", data, line)
                elif isinstance(data, (list, dict)):
                    self.dump(pid, data, line)
                return
        match = re.search(r"\b(qwen4_prefill_profile|FR_RESULT|FR_LOAD|(?:FR_)?INTERVALS?(?:_DUMP)?"
                          r"|intervals?(?:_dump)?)\b\s*[:=]?\s*(.*)", text)
        if not match:
            return
        tag, payload = match.groups()
        if tag == "qwen4_prefill_profile":
            fields = dict(re.findall(r"(\w+)=(\S+)", payload))
            for key, value in fields.items():
                if key.endswith("_ms"):
                    self.total(pid, f"prefill {key}", float(value) * 1e6, line,
                               mode=fields.get("mode"), chunks=fields.get("chunks"))
        elif tag in ("FR_RESULT", "FR_LOAD"):
            self.record(pid, tag, json.loads(payload), line)
        elif payload.startswith(("[", "{")):
            try:
                data = json.loads(payload)
            except json.JSONDecodeError:
                if tag.startswith("FR_"):
                    raise
                return  # Unrelated prose can also contain "interval [ ... ]".
            self.dump(pid, data, line)
        elif "end_ns=" in payload:
            fields = dict(re.findall(r"(\w+)=(\S+)", payload))
            self.interval(pid, {k: int(v) if k.endswith("_ns") else v
                                for k, v in fields.items()}, line)

    def result(self):
        for (pid, clock), intervals in self.intervals.items():
            # Preserve integer precision until after subtracting like clocks.
            origin = min(item[0] for item in intervals)
            ends = defaultdict(list)
            for start, end, lane, name, line in sorted(intervals):
                # Chrome slices on the same thread cannot cross one another.
                slots = ends[lane]
                slot = heapq.heappop(slots)[1] if slots and slots[0][0] <= start else len(slots)
                heapq.heappush(slots, (end, slot))
                self.event(pid, clock, lane, name, (start - origin) / 1000,
                           (end - start) / 1000, {"line": line}, slot)
        self.intervals.clear()
        return {"traceEvents": self.events}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("-o", "--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        check_outputs(args.logs, args.output)
        budget = InputBudget(64)
        with atomic_outputs(args.output) as (output,):
            output.write('{"traceEvents":[')
            trace = Trace(output)
            for pid, path in enumerate(args.logs, 1):
                trace.read(budget.lines(path, errors="replace"), pid)
                trace.result()  # Flush measured intervals one input at a time.
            output.write("]}\n")
    except (LimitExceeded, OSError, ValueError, RecursionError) as error:
        parser.exit(1, f"Trace conversion failed: {error}\n")


if __name__ == "__main__":
    main()
