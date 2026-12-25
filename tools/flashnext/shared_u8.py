"""Run from the repository root. The campaign supplies scripts/run1.py and bench/p*.ids.

identity CAMPAIGN MODEL OUTPUT freezes a release build and checks parity and dispatches.
abba CAMPAIGN MODEL OUTPUT times those same binaries only after identity succeeds.
It exits nonzero unless B wins every block and gains at least 5% at the median
for each context.
"""

import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import time


CONTEXTS = {4096: 6, 32768: 4}
FLAG = "SARAGOSSA_RUST_MOE_SHARED_U8"
PYTHON = [sys.executable, "-I", "-B"]
LOCK = [*PYTHON, "tools/gpulock.py", "run", "--owner", "shared-u8", "--prio", "25", "--"]
PASS = time.time_ns()
PROFILE = {"SARAGOSSA_FLASH_NEXT_PROFILE": "2", "SARAGOSSA_RUST_DECODE_PROFILE": "1",
           "SARAGOSSA_RUST_DECODE_PROFILE_SITES": "1", "SARAGOSSA_QWEN4_PROFILE_VERIFY_ROWS": "2"}


def build(out, name, *args):
    cmd = [*LOCK, "nice", "-n", "10", "env", "CARGO_BUILD_JOBS=2", "cargo", *args,
           "--release", "--locked", "--message-format=json"]
    lines = subprocess.check_output(cmd, text=True).splitlines()
    binaries = [m["executable"] for m in map(json.loads, lines)
                if m.get("executable") and m["target"]["name"] == "saragossa"]
    binary, = binaries
    shutil.copy2(binary, out / name)


def measure(out, label, env, *cmd):
    # run1 checks rest, temperature, load, busiest process and throttling while locked.
    journal = out / "runs.jsonl"
    for attempt in range(3):
        key = f"{PASS}-{label}-{attempt}"
        print(key, flush=True)
        run = subprocess.run([*LOCK, *PYTHON, out / "run1.py", journal, key, "--", *cmd], env=env)
        if run.returncode != 3 or not journal.is_file():
            run.check_returncode()
        record = json.loads(journal.read_text().splitlines()[-1])
        if record["label"] != key or record["rc"] != 0:
            raise SystemExit(f"{key} failed, see {out}")
        before = record["before"]
        if (record["valid"] and before["load"] < 2 and before["busiest"][0] <= 50
                and before["gpu_c"] is not None and before["gpu_c"] <= 50):
            return (out / f"{key}.out").read_text(), (out / f"{key}.err").read_text()
    raise SystemExit(f"{label} had no valid run")


def check(out, label, env, test, count=1):
    stdout, _ = measure(out, label, env, out / "tests", test, "--ignored", "--nocapture",
                        "--test-threads=1")
    if f"test result: ok. {count} passed;" not in stdout:
        raise SystemExit(f"{test} missing or incomplete")
    return stdout


def greedy(out, label, env, depth, expected=None):
    stdout, stderr = measure(out, label, env, out / "cli", "qwen4-greedy",
                             env["SARAGOSSA_QWEN4EXP_DIR"], "--backend", "metal", "--timings",
                             "--input-ids", "@" + env["SARAGOSSA_QWEN4_DIAG_IDS"],
                             "--max-tokens", "128", "--mtp-depth", str(depth))
    ids = json.loads(stdout)
    stats = json.loads(next(s for s in stderr.splitlines() if s.startswith("{")))
    if len(ids) != 128 or stats["tokens"] != 128 or (expected is not None and ids != expected):
        raise SystemExit(f"{label} greedy identity failed")
    return ids, stats


def identity(out, n, arms):
    check(out, f"{n}-resident", arms["B"], "shared_u8_resident_bitwise")
    for depth in (0, 1):
        ids, a = greedy(out, f"{n}-d{depth}-A", arms["A"], depth)
        _, b = greedy(out, f"{n}-d{depth}-B", arms["B"], depth, ids)
        if a["tokens_per_cycle"] != b["tokens_per_cycle"]:
            raise SystemExit(f"{n} d{depth} acceptance changed")
        print(n, depth, "tokens/cycle", a["tokens_per_cycle"])
    counts = []
    for arm, env in arms.items():
        report = check(out, f"{n}-profile-{arm}", {**env, **PROFILE}, "profile_qwen4_decode_verify")
        match = re.search(r"AR after .*?GPU .*?, ([\d.]+) dispatches/step", report)
        if not match:
            raise SystemExit(f"{n} missing AR profile for {arm}")
        counts.append(float(match[1]))
    print(n, "AR dispatches/step", counts)
    if not 0 < counts[1] < counts[0]:
        raise SystemExit("no dispatch reduction")


def abba(out, n, arms):
    expected, _ = greedy(out, f"{n}-warm-A", arms["A"], 0)
    greedy(out, f"{n}-warm-B", arms["B"], 0, expected)
    times = {"A": [], "B": []}
    ratios = []
    for block in range(CONTEXTS[n]):
        for i, arm in enumerate("BAAB" if block % 2 else "ABBA"):
            _, stats = greedy(out, f"{n}-b{block+1}-{i}-{arm}", arms[arm], 0, expected)
            times[arm].append(stats["decode_s"] * 1000 / 128)
        a, b = ([1000 / ms for ms in values[-2:]] for values in times.values())
        ratios.append(statistics.mean(b) / statistics.mean(a))
    for arm, values in times.items():
        p95 = sorted(values)[math.ceil(len(values) * 0.95) - 1]
        print(n, arm, "ms/token median, p95", statistics.median(values), p95)
    print(n, "paired throughput B/A", ratios, "median", statistics.median(ratios))
    return min(ratios) > 1 and statistics.median(ratios) >= 1.05


def main():
    if len(sys.argv) != 5 or sys.argv[1] not in ("identity", "abba"):
        raise SystemExit(__doc__)
    campaign, model, out = map(Path, sys.argv[2:])
    first = sys.argv[1] == "identity"
    if first:
        out.mkdir(parents=True)
        shutil.copy2(campaign / "scripts/run1.py", out)
        for n in CONTEXTS:
            shutil.copy2(campaign / f"bench/p{n}.ids", out)
        build(out, "tests", "test", "--lib", "--no-run")
        build(out, "cli", "build", "--bin", "saragossa")
    files = ("tests", "cli", "run1.py", "p4096.ids", "p32768.ids")
    flags = {"SARAGOSSA_QWEN4EXP_DIR": str(model.resolve()), "SARAGOSSA_QWEN4_PREFILL_FAST": "1"}
    freeze = {"flags": flags, "variable": FLAG, "profile": PROFILE,
              "driver": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "sha256": {f: hashlib.sha256((out / f).read_bytes()).hexdigest() for f in files}}
    passed = out / "identity.json"
    if not first and json.loads(passed.read_text()) != freeze:
        raise SystemExit("identity inputs changed")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SARAGOSSA_", "RETI_"))}
    if first:
        check(out, "kernels", {**env, FLAG: "1"}, "moe_decode_fast::shared_u8::", 2)
    results = []
    for n in CONTEXTS:
        ids = out / f"p{n}.ids"
        if len([v for v in ids.read_text().split(",") if v.strip()]) != n:
            raise SystemExit(f"unexpected prompt length for {n}")
        arms = {arm: {**env, **flags, "SARAGOSSA_QWEN4_DIAG_IDS": str(ids), FLAG: str(i)}
                for i, arm in enumerate("AB")}
        results.append((identity if first else abba)(out, n, arms))
    if first:
        passed.write_text(json.dumps(freeze, indent=2))
    else:
        passed_gain = all(results)
        print("Consistent gain of at least 5% at both contexts:", passed_gain)
        if not passed_gain:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
