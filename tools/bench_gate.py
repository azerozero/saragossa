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


def busiest():
    # The caller is the measured libtest (or its worker for block gates).
    # Resolve ancestry after reading the whole table, independent of ps order.
    raw = subprocess.check_output(["ps", "-A", "-o", "pid=,ppid=,%cpu="], text=True, timeout=5)
    children = {}
    loads = {}
    for line in raw.splitlines():
        pid, parent, percent = line.split()
        children.setdefault(int(parent), []).append(int(pid))
        value = float(percent.replace(",", "."))
        if not math.isfinite(value) or value < 0:
            raise ValueError("invalid CPU reading")
        loads[int(pid)] = value
    exclude = [os.getppid(), os.getpid()]
    while exclude:
        pid = exclude.pop()
        loads.pop(pid, None)
        exclude.extend(children.pop(pid, []))
    return max(loads.values())  # An empty process list is a failed sensor.


def snapshot():
    power = sensors.power_state()
    sample = json.loads(subprocess.check_output(
        ["macmon", "pipe", "-s", "1", "-i", "200"], text=True, timeout=5))
    soc = sensors.decode(sample)
    thermal = sensors.thermal(SimpleNamespace(latest=lambda: (None, soc)))
    return dict(time_ns=time.time_ns(), on_ac=power["on_ac"], low_power=power["low_power"],
                power_errors=power["errors"], **thermal, busiest_cpu=busiest(),
                load1=os.getloadavg()[0])


def veto(phase, reason):
    record = dict(phase=phase, reason=reason, slot=json.loads(os.environ.get("XTASK_SLOT", "null")))
    print("\nXTASK_VETO", json.dumps(record), flush=True)
    raise SystemExit(reason)


def admit(phase, peak=0):
    if not os.environ.get("GPU_LOCK_HELD"):
        raise SystemExit("bench gate requires gpulock")
    pause = Path(os.environ["XTASK_OUT"]) / "PAUSE"
    if phase == "rest":
        time.sleep(45)
    start = time.monotonic()
    hot_since = None
    while True:
        if pause.exists() or pause.parent.parent.joinpath("PAUSE").exists():
            raise SystemExit("campaign paused")
        state = snapshot()
        if phase == "end":
            state["peak_competitor_cpu"] = max(peak, state["busiest_cpu"])
        print("\nXTASK_SENSOR", json.dumps(dict(phase=phase, **state), allow_nan=False), flush=True)
        if state["power_errors"] or state["on_ac"] is not True or state["low_power"] is not False:
            veto(phase, "AC power or low-power mode check failed")
        if (state.get("error") or not state["raw"] or state["pressure"] is None
                or state["gpu_temp_c"] is None or not 0 <= state["load1"] < math.inf):
            veto(phase, "required sensor unavailable")
        if state["throttled"] or state["pressure"] != 0:
            veto(phase, "thermal pressure or throttling")
        if phase == "end":
            if state["peak_competitor_cpu"] > 50:
                veto(phase, "competitor exceeded 50% CPU")
            if state["load1"] >= 2:
                veto(phase, "one-minute load reached 2")
            return  # Keep normal temperature rise in the record.
        now = time.monotonic()
        if now - start >= 1800:
            veto(phase, "load gate timeout")
        if state["gpu_temp_c"] > 50:
            if hot_since is None:
                hot_since = now
            if now - hot_since >= 300:
                veto(phase, "cooldown timeout")
        else:
            hot_since = None
            if state["load1"] < 2 and state["busiest_cpu"] <= 50:
                return
        time.sleep(5)


def slot():
    admit("start")
    print("XTASK_READY", flush=True)
    peak = 0
    # Sample while the test runs. A competitor may exit before the end snapshot.
    while not select.select([sys.stdin], [], [], 1.0)[0]:
        peak = max(peak, busiest())
    # EOF means the request itself failed. Preserve that error.
    if sys.stdin.readline() == "end\n":
        admit("end", peak)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("rest", "start", "end", "slot"):
        raise SystemExit("expected rest, start, end or slot")
    if sys.argv[1] == "slot":
        slot()
    else:
        admit(sys.argv[1])
