"""Admission and snapshots for xtask. Run only inside tools/gpulock.py."""

import json
import math
import os
from pathlib import Path
import select
import subprocess
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench/competitors"))
import sensors  # noqa: E402


LAUNCHD_SERVICES = {"MTLCompilerService", "WindowServer",
                    "AGXCompilerService", "com.apple.AGXCompilerService",
                    "com.apple.MTLCompilerService", "powerd", "thermalmonitord"}
SENSOR_ERRORS = (OSError, subprocess.SubprocessError, ValueError, TypeError,
                 LookupError, AttributeError, OverflowError)


def harness_root(processes):
    # Only widen the exclusion to a verified ancestor. Walking all the way
    # to the shell or launchd would also hide unrelated work they launched.
    probe = os.getppid()
    root = int(os.environ.get("XTASK_HARNESS_PID", probe))
    pid = probe
    seen = set()
    while pid > 1 and pid in processes and pid not in seen:
        if pid == root:
            return pid
        seen.add(pid)
        pid = processes[pid]["ppid"]
    return probe if probe > 1 else os.getpid()


def busiest(*, competitors_only=False):
    raw = subprocess.check_output(["ps", "-A", "-ww", "-o", "pid=,ppid=,%cpu=,comm="],
                                  text=True, timeout=5)
    daemons = LAUNCHD_SERVICES.union(json.loads(os.environ.get("XTASK_ALLOW_DAEMONS", "[]")))
    daemons.discard("kernel_task")  # Only PID 0 can be the kernel.
    children = {}
    processes = {}
    for line in raw.splitlines():
        pid, parent, percent, command = line.split(maxsplit=3)
        pid, parent = int(pid), int(parent)
        children.setdefault(parent, []).append(pid)
        value = float(percent.replace(",", "."))
        if not math.isfinite(value) or value < 0:
            raise ValueError("invalid CPU reading")
        processes[pid] = dict(pid=pid, ppid=parent, comm=os.path.basename(command), cpu=value)
    # Resolve the full tree after parsing, independent of ps order. Include
    # the sampler itself even when its parent is missing from the snapshot.
    exclude = [harness_root(processes), os.getpid()]
    while exclude:
        pid = exclude.pop()
        processes.pop(pid, None)
        exclude.extend(children.pop(pid, []))
    candidates = processes.values()
    if competitors_only:
        candidates = (p for p in candidates
                      if not (p["pid"] == 0 and p["comm"] == "kernel_task")
                      and not (p["ppid"] == 1 and p["comm"] in daemons))
    # An empty process list is a failed sensor.
    return max(candidates, key=lambda p: p["cpu"])


def higher_cpu(peak, sample):
    return sample if peak is None or sample["cpu"] > peak["cpu"] else peak


def invalid_number(value):
    raise ValueError(f"invalid sensor number: {value}")


def snapshot(phase):
    power = sensors.power_state()
    sample = json.loads(subprocess.check_output(
        ["macmon", "pipe", "-s", "1", "-i", "200"], text=True, timeout=5),
        parse_constant=invalid_number)
    soc = sensors.decode(sample)
    thermal = sensors.thermal(SimpleNamespace(latest=lambda: (None, soc)))
    busy = busiest(competitors_only=phase == "end")
    return dict(time_ns=time.time_ns(), on_ac=power["on_ac"], low_power=power["low_power"],
                power_errors=power["errors"], **thermal, busiest_cpu=busy["cpu"], busiest=busy,
                load1=os.getloadavg()[0])


def veto(phase, reason, competitor=None):
    if competitor is not None:
        reason += " (pid={pid} ppid={ppid} comm={comm} cpu={cpu}%)".format(**competitor)
    record = dict(phase=phase, reason=reason, slot=json.loads(os.environ.get("XTASK_SLOT", "null")))
    print("\nXTASK_VETO", json.dumps(record), flush=True)
    raise SystemExit(reason)


def reading(phase, peak):
    try:
        state = snapshot(phase)
        if phase == "end":
            peak = higher_cpu(peak, state["busiest"])
            state["peak_competitor"] = peak
            state["peak_competitor_cpu"] = peak["cpu"]
        record = json.dumps(dict(phase=phase, **state), allow_nan=False)
        if (state["power_errors"] or state["on_ac"] is None or state["low_power"] is None
                or state.get("error") or not state["raw"] or state["pressure"] is None
                or state["gpu_temp_c"] is None or state["load1"] < 0):
            reason = "sensor_error"
            state = None
        elif state["on_ac"] is not True or state["low_power"] is not False:
            reason = "AC power or low-power mode check failed"
        elif state["throttled"] or state["pressure"] != 0:
            reason = "thermal pressure or throttling"
        else:
            reason = None
    except SENSOR_ERRORS:
        reason = "sensor_error"
        record = json.dumps(dict(phase=phase, error=reason))
        state = None
    return state, reason, record


def admit(phase, peak=None):
    if not os.environ.get("GPU_LOCK_HELD"):
        raise SystemExit("bench gate requires gpulock")
    out = Path(os.environ["XTASK_OUT"])
    if phase == "rest":
        time.sleep(45)
    deadline = time.monotonic() + 1800
    hot_since = None
    while True:
        if any((directory / "PAUSE").exists() or any(directory.glob("PAUSE.quiet.*"))
               for directory in (out, out.parent)):
            raise SystemExit("campaign paused")
        state, reason, record = reading(phase, peak)
        if phase == "end":
            print("\nXTASK_SENSOR", record, flush=True)
            if reason:
                veto(phase, reason)
            if state["peak_competitor_cpu"] > 50:
                veto(phase, "competitor exceeded 50% CPU", state["peak_competitor"])
            return  # The measured tree contributes to load1 and ordinary heat rise.
        now = time.monotonic()
        hot = state is not None and state["gpu_temp_c"] > 50
        if (now < deadline and not reason and not hot
                and state["load1"] < 2 and state["busiest_cpu"] <= 50):
            print("\nXTASK_SENSOR", record, flush=True)
            return
        print("\nXTASK_GATE_FAULT", record, flush=True)
        if now >= deadline:
            break
        if hot:
            if hot_since is None:
                hot_since = now
            if now - hot_since >= 300:
                veto(phase, "cooldown timeout")
        elif state is not None:
            hot_since = None
        time.sleep(min(5, deadline - now))
        if time.monotonic() >= deadline:
            break
    if not reason and state["busiest_cpu"] > 50:
        veto(phase, "load gate timeout", state["busiest"])
    veto(phase, reason or "load gate timeout")


def slot_gate(phase, peak=None):
    # libtest relays these lines to the worker before and after each gate.
    prefix = os.environ.get("XTASK_GATE_PREFIX", "")
    print(f"\n{prefix}XTASK_GATE_WAIT", flush=True)
    try:
        admit(phase, peak)
    finally:
        print(f"{prefix}XTASK_GATE_DONE", flush=True)


def slot():
    slot_gate("start")
    print("XTASK_READY", flush=True)
    peak = None
    # Sample while the test runs. A competitor may exit before the end snapshot.
    try:
        while not select.select([sys.stdin], [], [], 1.0)[0]:
            peak = higher_cpu(peak, busiest(competitors_only=True))
    except SENSOR_ERRORS:
        # Keep the pipe open until libtest asks for the closing evidence.
        # An early exit would lose the veto to a broken pipe in the probe.
        if sys.stdin.readline() == "end\n":
            veto("end", "sensor_error")
        return
    # EOF means the request itself failed. Preserve that error.
    if sys.stdin.readline() == "end\n":
        slot_gate("end", peak)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("rest", "start", "end", "slot"):
        raise SystemExit("expected rest, start, end or slot")
    if sys.argv[1] == "slot":
        slot()
    else:
        admit(sys.argv[1])
