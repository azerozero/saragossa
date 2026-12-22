"""Admission and snapshots for xtask. Run only inside tools/gpulock.py."""

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench/competitors"))
import sensors  # noqa: E402


def busiest():
    raw = subprocess.check_output(["ps", "-A", "-o", "pid=,%cpu="], text=True, timeout=5)
    loads = []
    for line in raw.splitlines():
        pid, percent = line.split()
        if int(pid) != os.getpid():
            value = float(percent.replace(",", "."))
            if not math.isfinite(value) or value < 0:
                raise ValueError("invalid CPU reading")
            loads.append(value)
    return max(loads)  # An empty process list is a failed sensor.


def snapshot():
    power = sensors.power_state()
    sample = json.loads(subprocess.check_output(
        ["macmon", "pipe", "-s", "1", "-i", "200"], text=True, timeout=5))
    soc = sensors.decode(sample)
    thermal = sensors.thermal(SimpleNamespace(latest=lambda: (None, soc)))
    return dict(time_ns=time.time_ns(), on_ac=power["on_ac"], low_power=power["low_power"],
                power_errors=power["errors"], **thermal, busiest_cpu=busiest(),
                load1=os.getloadavg()[0])


def admit(phase):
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
        print("\nXTASK_SENSOR", json.dumps(dict(phase=phase, **state), allow_nan=False), flush=True)
        if (state["power_errors"] or state["on_ac"] is not True or state["low_power"] is not False
                or state.get("error") or not state["raw"] or state["pressure"] is None
                or state["throttled"] or state["pressure"] != 0
                or state["gpu_temp_c"] is None or not 0 <= state["load1"] < math.inf):
            raise SystemExit("power, thermal or sensor veto")
        if phase == "end":
            return  # Keep normal temperature rise in the record.
        now = time.monotonic()
        if now - start >= 1800:
            raise SystemExit("load gate timeout")
        if state["gpu_temp_c"] > 50:
            hot_since = hot_since or now
            if now - hot_since >= 300:
                raise SystemExit("cooldown timeout")
        else:
            hot_since = None
            if state["load1"] < 2 and state["busiest_cpu"] <= 50:
                return
        time.sleep(5)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("rest", "start", "end"):
        raise SystemExit("expected rest, start or end")
    admit(sys.argv[1])
