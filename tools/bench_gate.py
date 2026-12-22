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


def busiest(*, competitors_only=False):
    # The caller is the measured libtest (or its worker for block gates).
    # Resolve ancestry after reading the whole table, independent of ps order.
    raw = subprocess.check_output(["ps", "-A", "-ww", "-o", "pid=,ppid=,%cpu=,comm="],
                                  text=True, timeout=5)
    daemons = LAUNCHD_SERVICES.union(json.loads(os.environ.get("XTASK_ALLOW_DAEMONS", "[]")))
    daemons.discard("kernel_task")  # Only PID 0 can be the kernel.
    children = {}
    loads = {}
    for line in raw.splitlines():
        pid, parent, percent, command = line.split(maxsplit=3)
        pid, parent = int(pid), int(parent)
        children.setdefault(parent, []).append(pid)
        value = float(percent.replace(",", "."))
        if not math.isfinite(value) or value < 0:
            raise ValueError("invalid CPU reading")
        name = os.path.basename(command)
        if competitors_only and ((pid == 0 and name == "kernel_task")
                                 or (parent == 1 and name in daemons)):
            continue
        loads[pid] = value
    exclude = [os.getppid(), os.getpid()]
    while exclude:
        pid = exclude.pop()
        loads.pop(pid, None)
        exclude.extend(children.pop(pid, []))
    return max(loads.values())  # An empty process list is a failed sensor.


def invalid_number(value):
    raise ValueError(f"invalid sensor number: {value}")


def snapshot(phase):
    power = sensors.power_state()
    sample = json.loads(subprocess.check_output(
        ["macmon", "pipe", "-s", "1", "-i", "200"], text=True, timeout=5),
        parse_constant=invalid_number)
    soc = sensors.decode(sample)
    thermal = sensors.thermal(SimpleNamespace(latest=lambda: (None, soc)))
    return dict(time_ns=time.time_ns(), on_ac=power["on_ac"], low_power=power["low_power"],
                power_errors=power["errors"], **thermal, busiest_cpu=busiest(competitors_only=phase == "end"),
                load1=os.getloadavg()[0])


def veto(phase, reason):
    record = dict(phase=phase, reason=reason, slot=json.loads(os.environ.get("XTASK_SLOT", "null")))
    print("\nXTASK_VETO", json.dumps(record), flush=True)
    raise SystemExit(reason)


def reading(phase, peak):
    try:
        state = snapshot(phase)
        if phase == "end":
            state["peak_competitor_cpu"] = max(peak, state["busiest_cpu"])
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


def admit(phase, peak=0):
    if not os.environ.get("GPU_LOCK_HELD"):
        raise SystemExit("bench gate requires gpulock")
    pause = Path(os.environ["XTASK_OUT"]) / "PAUSE"
    if phase == "rest":
        time.sleep(45)
    deadline = time.monotonic() + 1800
    hot_since = None
    while True:
        if pause.exists() or pause.parent.parent.joinpath("PAUSE").exists():
            raise SystemExit("campaign paused")
        state, reason, record = reading(phase, peak)
        if phase == "end":
            print("\nXTASK_SENSOR", record, flush=True)
            if reason:
                veto(phase, reason)
            if state["peak_competitor_cpu"] > 50:
                veto(phase, "competitor exceeded 50% CPU")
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
    veto(phase, reason or "load gate timeout")


def slot_gate(phase, peak=0):
    # libtest relays these lines to the worker before and after each gate.
    prefix = os.environ.get("XTASK_GATE_PREFIX", "")
    print(f"\n{prefix}XTASK_GATE_WAIT", flush=True)
    try:
        admit(phase, peak)
    finally:
        print(f"{prefix}XTASK_GATE_DONE", flush=True)


def slot():
    # Keep the start phase and slot together. Only slot zero is admission
    # for the block's retry budget.
    slot_gate("start")
    print("XTASK_READY", flush=True)
    peak = 0
    # Sample while the test runs. A competitor may exit before the end snapshot.
    try:
        while not select.select([sys.stdin], [], [], 1.0)[0]:
            peak = max(peak, busiest(competitors_only=True))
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
