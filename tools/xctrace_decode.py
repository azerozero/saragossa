"""Match sampled shaders to serial Flash-Next AR buffers in one Instruments run."""

from collections import defaultdict
from dataclasses import dataclass, field
from itertools import chain, groupby
import math
from pathlib import Path
import re
import shlex


def buffer_id(value):
    raw = str(value)
    if not re.fullmatch(r"[0-9]{1,20}|0[xX][0-9a-fA-F]{1,16}", raw):
        raise ValueError("Missing or invalid cmdbuffer-id in decode window")
    ident = int(raw, 16 if raw.lower().startswith("0x") else 10)
    if not 0 < ident < 2**64 - 1:
        raise ValueError("Invalid cmdbuffer-id in decode window")
    return str(ident)


def union(spans):
    """Coalesce sorted half-open nanosecond intervals, preserving holes."""
    start = end = None
    for left, right in spans:
        if start is None:
            start, end = left, right
        elif left > end:
            yield start, end
            start, end = left, right
        else:
            end = max(end, right)
    if start is not None:
        yield start, end


@dataclass
class Buffer:
    ident: str
    start: int
    end: int
    busy: int = 0
    samples: list = field(default_factory=list)
    prefill: bool = False


def command_buffers(samples, encoders):
    """Both tables use the same GPU clock. Never assign a sample across a gap."""
    devices = {(args.get("pid"), args.get("gpu")) for *_, args in chain(samples, encoders)}
    if len(devices) != 1 or not next(iter(devices))[0]:
        raise ValueError("Decode requires one PID and GPU across both tables. Use --process PID.")
    buffers = {}
    index = 0
    previous_end = 0
    for ident, rows in groupby(encoders, key=lambda row: buffer_id(row[4].get("cmdbuffer-id"))):
        if ident in buffers:
            raise ValueError("Interleaved or reused cmdbuffer-id in decode window")
        spans = list(union((start, start + dur) for start, dur, *_ in rows))
        command = Buffer(ident, spans[0][0], spans[-1][1])
        if command.start < previous_end:
            raise ValueError("Overlapping command buffers in decode window")
        buffers[ident] = command
        previous_end = command.end
        for start, end in spans:
            command.busy += end - start
            while index < len(samples) and samples[index][0] < end:
                row = samples[index]
                index += 1
                if row[0] >= start and row[0] + row[1] <= end:
                    command.samples.append(row)
                    if row[2].startswith(("steel_attention_", "moe_seg_", "gemm_nax_",
                                          "flash_next_ple_conv_add_rows_")):
                        command.prefill = True
    return buffers


def launch_steps(run, pid):
    """Only the fixed-count, successful AR launch makes --max-tokens evidence."""
    if run is None:
        return None
    targets = [p for p in run.findall("./info/target/process[@type='launched']")
               if p.get("pid") == pid]
    if len(targets) != 1:
        return None
    target = targets[0]
    if target.get("return-exit-status", "0") != "0":
        raise ValueError("Incomplete Instruments launch")
    args = shlex.split(target.get("arguments", ""))
    if (args[:2] == ["-I", "-B"] and args[3:4] == ["--target"]
            and Path(args[2]).name == "metal_trace_record.py"):
        args = args[7:]  # metal_trace_record.py --target TICKET CWD BIN
    if args[:1] != ["qwen4-greedy"]:
        return None

    def option(key):
        if args.count(key) != 1 or args[-1] == key:
            return ""
        return args[args.index(key) + 1]

    if "--mtp-depth" in args and option("--mtp-depth") != "0":
        raise ValueError("Decode window requires --mtp-depth 0")
    count = option("--max-tokens")
    if (target.get("return-exit-status") == "0" and option("--mtp-depth") == "0"
            and re.fullmatch(r"[1-9][0-9]{0,8}", count)):
        return int(count)
    return None


def chrome_commands(events):
    for e in events:
        if e.get("name") == "accelerations" and isinstance(e.get("args"), dict):
            mode = e["args"].get("generation_mode")
            if isinstance(mode, dict):
                mode = mode.get("value")
            if mode not in (None, "ar"):
                raise ValueError("Decode window requires AR generation")
        if e.get("cat") == "Metal shader sample":
            raise ValueError("Use the original Chrome trace without imported shader samples")
    parents = [e for e in events if e.get("pid") == 2 and e.get("ph") == "X"
               and e.get("cat") not in ("GPU section", "GPU dispatch", "GPU untracked")]
    if not parents:
        return [], []
    seen = set()
    for e in parents:
        if (not isinstance(e.get("args", {}), dict)
                or not isinstance(e.get("args", {}).get("clock", ""), str)
                or type(e.get("tid", 0)) is not int
                or any(type(e.get(k)) not in (int, float) or not 0 <= e[k] < 2**64 / 1000
                       for k in ("ts", "dur")) or not e["dur"]):
            raise ValueError("Invalid Chrome GPU command buffer")
        if "cmdbuffer-id" in e.get("args", {}):
            ident = buffer_id(e["args"]["cmdbuffer-id"])
            if ident in seen:
                raise ValueError("Repeated Chrome cmdbuffer-id")
            seen.add(ident)
    parents.sort(key=lambda e: e["ts"])
    steps = [e for e in parents if e.get("name") == "AR step"]
    prefix = parents[:len(parents) - len(steps)]
    if (not steps or any(e.get("name") not in ("prefill chunk", "prefill replay") for e in prefix)
            or len({e.get("args", {}).get("clock") for e in parents}) != 1
            or len({e.get("tid") for e in steps}) != 1
            or any(a["ts"] + a["dur"] > b["ts"] + 0.001 for a, b in zip(parents, parents[1:]))):
        raise ValueError("Expected one serial Chrome GPU sequence of prefill followed by AR steps")
    return prefix, steps


def select_buffers(buffers, prefix, steps, expected):
    if expected and steps and expected != len(steps):
        raise ValueError("Chrome AR step count disagrees with the completed launch")
    if any("cmdbuffer-id" in e.get("args", {}) for e in steps):
        ids = [buffer_id(e.get("args", {}).get("cmdbuffer-id")) for e in steps]
        if not set(ids) <= buffers.keys():
            raise ValueError("Chrome AR cmdbuffer-id values must match distinct Instruments buffers")
        selected = [buffers[key] for key in ids]
        if any(a.end > b.start for a, b in zip(selected, selected[1:])):
            raise ValueError("Chrome and Instruments disagree on AR buffer order")
        return selected, "Chrome cmdbuffer-id"

    count = len(steps) or expected
    ordered = list(buffers.values())
    if not count or count >= len(ordered):
        raise ValueError("Need a prefill buffer and an unambiguous AR count. Supply --merge from "
                         "the same run with SARAGOSSA_RUST_DECODE_PROFILE=1.")
    before, selected = ordered[:-count], ordered[-count:]
    if prefix:
        if len(prefix) != len(before):
            raise ValueError("Chrome prefill count disagrees with Instruments")
        for event, command in zip(prefix, before):
            args = event.get("args", {})
            if "cmdbuffer-id" in args and buffer_id(args["cmdbuffer-id"]) != command.ident:
                raise ValueError("Chrome prefill cmdbuffer-id disagrees with Instruments")
    elif not before[-1].prefill:
        raise ValueError("No sampled bulk prefill kernel immediately before the trailing AR buffers")
    if any(b.prefill for b in selected):
        raise ValueError("Bulk prefill kernel inside the proposed decode window")
    source = "Chrome" if steps else "launch"
    return selected, f"trailing buffers after prefill ({source})"


def coverage(rows):
    return sum(b - a for a, b in union((start, start + dur) for start, dur, *_ in rows))


def family(name):
    # Instruments appends a numeric pipeline index, even to identical functions.
    name = re.sub(r" \([0-9]+\)$", "", name)
    for group in ("affine_qmv", "dense_qmv", "flash_next_index_topk_decode", "argmax",
                  "steel_attention", "moe_seg", "gemm_nax"):
        if name.startswith(group + "_"):
            return group
    return name


@dataclass
class DecodeWindow:
    rows: list
    origin: int
    anchor: float
    count: int
    method: str
    step_ns: float
    busy_ns: int

    def report(self, top, *, encoders=False):
        groups = defaultdict(list)
        for row in self.rows:
            groups[family(row[2])].append(row)
        totals = {key: coverage(rows) for key, rows in groups.items()}
        scale = self.count * 1e6
        print(f"Decode: {self.count} AR steps via {self.method}, {self.step_ns / scale:.6f} ms/step")
        if encoders:
            print("encoder ms/step  % step     rows  encoder label")
        else:
            print("sampled ms/step  % step     rows  kernel family")
        for key in sorted(totals, key=lambda k: (-totals[k], k))[:top]:
            ns = totals[key]
            print(f"{ns / scale:15.6f} {100 * ns / self.step_ns:7.2f}% {len(groups[key]):8}  {key}")
        if encoders:
            return
        sampled = coverage(self.rows)
        idle = self.busy_ns - sampled
        print(f"Encoder busy {self.busy_ns / scale:.6f} ms/step, sampled {sampled / scale:.6f} ms/step")
        print(f"inter-dispatch / idle estimate: {idle / scale:.6f} ms/step "
              f"({100 * idle / self.step_ns:.2f}% of step, includes unsampled work)")


def decode_window(samples, encoders, events, run):
    buffers = command_buffers(samples or [], encoders)
    prefix, steps = chrome_commands(events)
    expected = launch_steps(run, encoders[0][4]["pid"])
    selected, method = select_buffers(buffers, prefix, steps, expected)
    origin = selected[0].start
    anchor = 0
    step_ns = sum(b.end - b.start for b in selected)
    if steps:
        # Find one offset which fits every encoder envelope inside its GPU
        # parent. The CPU clock and the first shader sample are not anchors.
        lower = max(e["ts"] - (b.start - origin) / 1000 for e, b in zip(steps, selected))
        upper = min(e["ts"] + e["dur"] - (b.end - origin) / 1000 for e, b in zip(steps, selected))
        if lower > upper + 0.001:
            raise ValueError("No common GPU time offset for Chrome and Instruments AR buffers")
        anchor = lower
        step_ns = math.fsum(e["dur"] for e in steps) * 1000
        method += ", Chrome GPU duration"
    else:
        method += ", encoder span proxy"
    rows = []
    if samples is None:
        # The stock template has no Shader Timeline. Keep every activity
        # interval for the selected commands, including fragmented encoders.
        indices = {b.ident: i for i, b in enumerate(selected)}
        for row in encoders:
            ident = buffer_id(row[4]["cmdbuffer-id"])
            if ident in indices:
                row[4].update({"cmdbuffer-id": ident, "decode_step": indices[ident]})
                rows.append(row)
    for index, command in enumerate(selected):
        for row in command.samples:
            row[4].update({"cmdbuffer-id": command.ident, "decode_step": index})
            rows.append(row)
    if not rows:
        raise ValueError("No shader samples inside decode encoders")
    return DecodeWindow(rows, origin, anchor, len(selected), method, step_ns, sum(b.busy for b in selected))
