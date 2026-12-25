"""Join campaign windows to measure_watch JSONL files. Python stdlib only."""

import argparse
import bisect
import datetime
import json
import math
import pathlib
import re
import sys
import tempfile
import time

WATCH_DIR = "~/.local/share/saragossa/watch"
LOCK_LOG = "~/.cache/saragossa/gpu.lock.log.jsonl"


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def rows(path):
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected an object")
                yield row
            except ValueError as error:
                # The daemon may still be writing the last line.
                print(f"{path.name}:{line_no}: skipped: {error}", file=sys.stderr)


def since_time(text):
    relative = re.fullmatch(r"(\d+(?:\.\d+)?)([smhd])", text)
    if relative:
        return time.time() - float(relative[1]) * dict(s=1, m=60, h=3600, d=86400)[relative[2]]
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("since must be an epoch or a duration such as 2h")
    return value


def windows(args):
    result = []
    refused = set()
    for row in rows(pathlib.Path(args.runs or args.gpulock).expanduser()):
        if args.gpulock:
            # Early mixed journals also logged releases after a preflight
            # refusal. Exit status alone cannot distinguish a real child.
            pid = row.get("pid")
            if row.get("event") == "acquire":
                refused.discard(pid)
            if row.get("event") in ("refused_power", "refused_memory"):
                refused.add(pid)
            if row.get("event") != "release" or pid in refused:
                continue
            if row.get("class", "gpu") == "cpu" and not args.include_cpu:
                continue
            end, duration = row.get("ts"), row.get("duration_s")
            if not number(end) or not number(duration) or duration <= 0:
                continue  # Manual releases have no measured holding interval.
            row = dict(row, t_start=end - duration, t_end=end, label=row.get("owner"))
        start, end = row.get("t_start"), row.get("t_end")
        if not number(start) or not number(end) or end <= start:
            raise ValueError("each run needs finite t_start < t_end")
        if args.since is not None and end < args.since:
            continue
        if args.owner is not None and row.get("owner", row.get("label")) != args.owner:
            continue
        result.append(row)
    return result


def samples(directory, runs):
    dates = set()
    for run in runs:
        day = datetime.datetime.fromtimestamp(run["t_start"]).date() - datetime.timedelta(days=1)
        last = datetime.datetime.fromtimestamp(run["t_end"]).date() + datetime.timedelta(days=1)
        while day <= last:
            dates.add(day)
            day += datetime.timedelta(days=1)
    result = {}
    for day in sorted(dates):
        path = directory / f"watch-{day:%Y%m%d}.jsonl"
        if path.is_file():
            for row in rows(path):
                if row.get("kind") == "s" and number(row.get("t")):
                    result[row["t"]] = row
    return sorted(result.values(), key=lambda row: row["t"])


def overlap(row, run):
    dt = row.get("dt")
    if not number(dt) or dt <= 0:
        dt = 1.0
    return max(0, min(row["t"], run["t_end"]) - max(row["t"] - dt, run["t_start"]))


def covered_seconds(intervals):
    total, end = 0.0, -math.inf
    for start, stop in sorted(intervals):
        total += max(0, stop - max(start, end))
        end = max(end, stop)
    return total


def mean(values, weights):
    if not values:
        return None
    return sum(value * weight for value, weight in zip(values, weights)) / sum(weights)


def audit(run, selected, args):
    duration, n = run["t_end"] - run["t_start"], 0
    gpu, load, thermal, watts, temps, mem = [], [], [], [], [], []
    ignored_gpu = []
    gpu_weights, watts_weights = [], []
    intervals = {key: [] for key in ("gpu", "load", "thermal", "mem")}
    processes, changes, previous_thermal = {}, 0, None
    for row in selected:
        weight = overlap(row, run)
        if weight <= 0:
            continue
        end = min(row["t"], run["t_end"])
        interval = (end - weight, end)
        n += 1
        if row.get("gpu_ok") and number(row.get("gpu_foreign_pct")):
            gpu_weights.append(weight)
            intervals["gpu"].append(interval)
            ignored_pct = 0
            for pid, item in (row.get("gpu") or {}).items():
                if isinstance(item, dict) and number(item.get("pct")):
                    if item.get("name") in args.ignore:
                        ignored_pct += item["pct"]
                        continue
                    process = processes.setdefault(pid, dict(name=item.get("name"), pid=pid, total=0))
                    process["total"] += item["pct"] * weight
            ignored_gpu.append(ignored_pct)
            gpu.append(max(0, row["gpu_foreign_pct"] - ignored_pct))
        loads = row.get("load")
        if isinstance(loads, list) and loads and number(loads[0]):
            load.append(loads[0])
            intervals["load"].append(interval)
        level = row.get("thermal")
        if number(level):
            thermal.append(level)
            intervals["thermal"].append(interval)
            if previous_thermal is not None and level != previous_thermal:
                changes += 1
        previous_thermal = level if number(level) else None
        for key, values in (("watts", watts), ("gpu_temp_c", temps)):
            if number(row.get(key)):
                values.append(row[key])
                if key == "watts":
                    watts_weights.append(weight)
        pressure = (row.get("mem") or {}).get("pressure")
        if number(pressure):
            mem.append(pressure)
            intervals["mem"].append(interval)
    top = max(processes.values(), key=lambda item: item["total"], default=None)
    if top:
        top = dict(name=top["name"], pid=top["pid"], mean_pct=top["total"] / sum(gpu_weights))
    coverage = {"coverage_" + key: covered_seconds(spans) / duration for key, spans in intervals.items()}
    result = dict(run, n=n, duration_s=duration, **coverage, coverage=min(coverage.values()),
                  gpu_foreign_mean_pct=mean(gpu, gpu_weights), gpu_foreign_max_pct=max(gpu, default=None),
                  ignored_gpu_mean_pct=mean(ignored_gpu, gpu_weights),
                  ignored_gpu_max_pct=max(ignored_gpu, default=None),
                  top_foreign=top, load_max=max(load, default=None), thermal_levels=sorted(set(thermal)),
                  thermal_changes=changes, watts_mean=mean(watts, watts_weights), watts_max=max(watts, default=None),
                  gpu_temp_max=max(temps, default=None), mem_pressure_max=max(mem, default=None),
                  sensor_n=dict(gpu=len(gpu), load=len(load), thermal=len(thermal), mem=len(mem)))
    reasons = []
    for hit, reason in (
        (result["coverage"] < args.min_coverage, "no_coverage"),
        (bool(gpu) and result["gpu_foreign_mean_pct"] > args.gpu_mean, "gpu_mean"),
        (bool(gpu) and result["gpu_foreign_max_pct"] > args.gpu_max, "gpu_spike"),
        (bool(ignored_gpu) and result["ignored_gpu_mean_pct"] > args.ignored_gpu_mean, "ambient_gpu"),
        (bool(load) and result["load_max"] >= args.load_max, "load"),
        (any(level > args.thermal_max for level in thermal), "thermal"),
        (bool(mem) and result["mem_pressure_max"] >= args.mem_pressure, "mem_pressure"),
    ):
        if hit:
            reasons.append(reason)
    return dict(result, verdict="SUSPECT" if reasons else "CLEAN", reasons=reasons)


def abba(results, args):
    """Assess perturbations. bench/ab.py checks pass order against the plan."""
    blocks = {}
    for row in results:
        if args.block_key in row:
            key = json.dumps(row[args.block_key], sort_keys=True)
            blocks.setdefault(key, []).append(row)
    result = []
    for key, passes in blocks.items():
        arms = {}
        for row in passes:
            arm = json.dumps(row.get(args.arm_key), sort_keys=True)
            arms.setdefault(arm, []).append(row)
        suspect = [any(row["verdict"] == "SUSPECT" for row in arm) for arm in arms.values()]
        means = []
        for arm in arms.values():
            seconds = sum(row["coverage_gpu"] * row["duration_s"] for row in arm)
            if seconds:
                means.append(sum((row["gpu_foreign_mean_pct"] or 0) * row["coverage_gpu"] * row["duration_s"]
                                 for row in arm) / seconds)
        gap = max(means) - min(means) if len(means) > 1 else 0
        same = len({tuple(row["reasons"]) for row in passes}) == 1
        if len(passes) != 4 or len(arms) != 2 or "null" in arms:
            verdict = "MALFORMED"
            reason = "pass_count" if len(passes) != 4 else "missing_arm" if "null" in arms else "arm_count"
        elif len(set(suspect)) > 1 or gap > args.abba_gpu_gap:
            verdict, reason = "MIXED", "arm_verdicts" if len(set(suspect)) > 1 else "gpu_gap"
        elif all(row["verdict"] == "CLEAN" for row in passes):
            verdict, reason = "CLEAN", ""
        elif all(row["verdict"] == "SUSPECT" for row in passes) and same:
            verdict, reason = "CONTAMINATED", ",".join(passes[0]["reasons"])
        else:
            verdict, reason = "MIXED", "different_contamination"
        result.append(dict(block=json.loads(key), verdict=verdict, reasons=reason, gpu_gap=gap))
    return result


def run_audit(args):
    runs = windows(args)
    data = samples(pathlib.Path(args.watch_dir).expanduser(), runs)
    times = [row["t"] for row in data]
    return [audit(run, data[bisect.bisect_right(times, run["t_start"]):], args) for run in runs]


def table(headers, data, out):
    data = [[str(value).replace("\n", " ").replace("\t", " ") for value in row] for row in data]
    widths = [max(len(header), *(len(row[i]) for row in data)) if data else len(header)
              for i, header in enumerate(headers)]
    for row in [headers, *data]:
        print("  ".join(value.ljust(width) for value, width in zip(row, widths)).rstrip(), file=out)


def display(results, args, out):
    def fmt(value):
        return "-" if value is None else f"{value:.2f}"
    data = []
    for index, row in enumerate(results, 1):
        top = row["top_foreign"]
        data.append([row.get("label", index), row.get(args.arm_key, "-"),
                     row.get(args.block_key, "-"), row["n"], fmt(row["coverage"]),
                     fmt(row["gpu_foreign_mean_pct"]) + "/" + fmt(row["gpu_foreign_max_pct"]),
                     fmt(row["ignored_gpu_mean_pct"]) + "/" + fmt(row["ignored_gpu_max_pct"]),
                     f'{top["name"]}({top["pid"]}) {top["mean_pct"]:.2f}' if top else "-",
                     fmt(row["load_max"]), ",".join(map(str, row["thermal_levels"])) or "-",
                     row["thermal_changes"], fmt(row["watts_mean"]) + "/" + fmt(row["watts_max"]),
                     fmt(row["gpu_temp_max"]), fmt(row["mem_pressure_max"]), row["verdict"],
                     ",".join(row["reasons"]) or "-"])
    table(["PASS", "ARM", "BLOCK", "N", "COV", "GPU mean/max %", "IGN mean/max %", "TOP mean %",
           "LOAD", "THERM", "CHG", "W mean/max", "GPU C", "MEM", "VERDICT", "REASONS"], data, out)
    if args.abba:
        print(file=out)
        table(["BLOCK", "VERDICT", "GPU gap", "REASONS"],
              [[row["block"], row["verdict"], fmt(row["gpu_gap"]), row["reasons"] or "-"]
               for row in abba(results, args)], out)


class IgnoreName(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        names = [*getattr(namespace, self.dest), values] if values else []
        setattr(namespace, self.dest, names)


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group()
    source.add_argument("--runs")
    source.add_argument("--gpulock", nargs="?", const=LOCK_LOG)
    cli.add_argument("--include-cpu", action="store_true",
                     help="include CPU releases from the selected --gpulock journal")
    cli.add_argument("--watch-dir", default=WATCH_DIR)
    cli.add_argument("--since", type=since_time)
    cli.add_argument("--owner")
    cli.add_argument("--json", nargs="?", const="-", metavar="FILE")
    cli.add_argument("--abba", action="store_true")
    cli.add_argument("--block-key", default="block")
    cli.add_argument("--arm-key", default="arm")
    cli.add_argument("--ignore", action=IgnoreName, default=["WindowServer"], metavar="NAME",
                     help="add an exact process name to ignore (repeatable; default: WindowServer); '' clears")
    cli.add_argument("--no-ignore", dest="ignore", action="store_const", const=[],
                     help="clear the ignored process names")
    for name, default in (("gpu-mean", 2), ("gpu-max", 10), ("ignored-gpu-mean", 15), ("load-max", 2),
                          ("thermal-max", 0), ("mem-pressure", 2),
                          ("min-coverage", .8), ("abba-gpu-gap", 2)):
        cli.add_argument("--" + name, type=float, default=default)
    cli.add_argument("--selftest", action="store_true")
    return cli


def selftest():
    with tempfile.TemporaryDirectory(prefix="measure-audit-") as temp:
        directory = pathlib.Path(temp)
        base = datetime.datetime(2025, 1, 2, 12).timestamp()
        runs, data = [], []
        for i, label in enumerate(("clean", "spike", "load", "thermal", "memory", "empty",
                                   "idle_compositor", "busy_compositor")):
            runs.append(dict(t_start=base + i * 10, t_end=base + (i + 1) * 10,
                             label=label, arm="A" if i == 0 else "B", block=1))
            for second in range(1, 11) if label != "empty" else ():
                pct = 11 if label == "spike" and second == 5 else 0
                name = "game"
                if label in ("idle_compositor", "busy_compositor"):
                    pct = 6 if label == "idle_compositor" else 20
                    name = "WindowServer"
                data.append(dict(kind="s", t=base + i * 10 + second, gpu_ok=True,
                                 gpu_foreign_pct=pct, gpu={"7": dict(name=name, pct=pct)},
                                 load=[2 if label == "load" else 0, 0, 0],
                                 thermal=1 if label == "thermal" and second > 5 else 0,
                                 mem=dict(pressure=2 if label == "memory" else 1),
                                 watts=20, gpu_temp_c=40))
        run_path = directory / "runs.jsonl"
        run_path.write_text("".join(json.dumps(row) + "\n" for row in runs))
        day = datetime.datetime.fromtimestamp(base).strftime("%Y%m%d")
        (directory / f"watch-{day}.jsonl").write_text(
            '{"kind":"header","version":1}\n' + "".join(json.dumps(row) + "\n" for row in data))
        args = parser().parse_args(["--runs", str(run_path), "--watch-dir", temp, "--abba"])
        result = run_audit(args)
        assert [row["reasons"] for row in result] == [[], ["gpu_spike"], ["load"],
                                                      ["thermal"], ["mem_pressure"], ["no_coverage"],
                                                      [], ["ambient_gpu"]]
        assert result[0]["verdict"] == "CLEAN" and result[0]["coverage"] == 1
        assert result[1]["top_foreign"]["mean_pct"] == 1.1
        assert result[3]["thermal_changes"] == 1
        for row, pct, verdict in ((result[6], 6, "CLEAN"), (result[7], 20, "SUSPECT")):
            assert row["verdict"] == verdict and row["top_foreign"] is None
            assert row["gpu_foreign_mean_pct"] == row["gpu_foreign_max_pct"] == 0
            assert row["ignored_gpu_mean_pct"] == row["ignored_gpu_max_pct"] == pct
        assert result[0]["ignored_gpu_mean_pct"] == result[0]["ignored_gpu_max_pct"] == 0
        assert result[5]["ignored_gpu_mean_pct"] is result[5]["ignored_gpu_max_pct"] is None
        for field in ("gpu_foreign_max_pct", "load_max", "watts_max", "gpu_temp_max", "mem_pressure_max"):
            assert result[5][field] is None
        assert result[1]["gpu_foreign_max_pct"] == 11
        assert result[2]["load_max"] == args.load_max
        assert result[4]["mem_pressure_max"] == args.mem_pressure
        assert abba(result[:2] * 2, args)[0]["verdict"] == "MIXED"
        assert abba([result[1], dict(result[1], arm="A")] * 2, args)[0]["verdict"] == "CONTAMINATED"
        clean_block = [result[0], dict(result[0], arm="B")] * 2
        assert abba(clean_block, args)[0]["verdict"] == "CLEAN"  # Order is not checked.
        assert abba([result[0]] * 3 + [clean_block[1]], args)[0]["verdict"] == "CLEAN"
        for block in (clean_block[:2], clean_block[:3], clean_block + [result[0]],
                      [result[0]] * 4, clean_block[:3] + [dict(result[0], arm="C")],
                      [dict(result[0], arm=arm) for arm in "ABCD"],
                      [dict(result[0], arm=None)] * 2 + [result[0]] * 2):
            assert abba(block, args)[0]["verdict"] == "MALFORMED"

        # Clip both boundary samples; the largest sample lies after the pass end.
        window = dict(t_start=base, t_end=base + 4, arm="A", block=2)
        template = data[0]
        partial = [dict(template, t=base + t, dt=dt, gpu_foreign_pct=pct,
                        gpu={pid: dict(name=pid, pct=pct)}, watts=pct)
                   for t, dt, pct, pid in ((-1, 1, 99, "outside"), (0, 1, 99, "outside"),
                                          (1, 2, 0, "7"), (3.5, 2.5, 2, "7"),
                                          (5, 1.5, 8, "8"), (6, 1, 99, "outside"))]
        weighted = audit(window, partial, args)
        assert weighted["n"] == 3 and weighted["coverage"] == 1
        assert weighted["gpu_foreign_mean_pct"] == weighted["watts_mean"] == 2.25
        assert weighted["gpu_foreign_max_pct"] == 8 and weighted["reasons"] == ["gpu_mean"]
        assert weighted["top_foreign"] == dict(name="7", pid="7", mean_pct=1.25)
        assert weighted["sensor_n"] == dict.fromkeys(("gpu", "load", "thermal", "mem"), 3)

        # Ignored GPU uses the same clipped overlaps and stays out of the top process.
        ambient = [dict(row, gpu_foreign_pct=row["gpu_foreign_pct"] + pct,
                        gpu={**row["gpu"], "9": dict(name="WindowServer", pct=pct)})
                   for row, pct in zip(partial, (99, 99, 4, 8, 20, 99))]
        adjusted = audit(window, ambient, args)
        assert adjusted["ignored_gpu_mean_pct"] == 8.5 and adjusted["ignored_gpu_max_pct"] == 20
        assert adjusted["gpu_foreign_mean_pct"] == weighted["gpu_foreign_mean_pct"]
        assert adjusted["gpu_foreign_max_pct"] == weighted["gpu_foreign_max_pct"]
        assert adjusted["top_foreign"] == weighted["top_foreign"]
        assert adjusted["reasons"] == weighted["reasons"]

        # Ignore options add exact names or clear the list in command-line order.
        cli = parser()
        custom = cli.parse_args(["--ignore", "game", "--ignore", "helper"])
        assert custom.ignore == ["WindowServer", "game", "helper"]
        assert cli.parse_args([]).ignore == ["WindowServer"]
        whole = dict(template, t=base + 4, dt=4, gpu_foreign_pct=8,
                     gpu={"9": dict(name="WindowServer", pct=6), "7": dict(name="game", pct=2)})
        assert audit(window, [whole], custom)["ignored_gpu_mean_pct"] == 8
        for clear in (["--ignore", ""], ["--no-ignore"]):
            cleared = cli.parse_args(["--ignore", "game", *clear])
            assert cleared.ignore == []
            unfiltered = audit(window, [whole], cleared)
            assert unfiltered["gpu_foreign_mean_pct"] == 8
            assert unfiltered["ignored_gpu_mean_pct"] == unfiltered["ignored_gpu_max_pct"] == 0
            assert unfiltered["top_foreign"]["name"] == "WindowServer"
            assert unfiltered["reasons"] == ["gpu_mean"]
            assert cli.parse_args([*clear, "--ignore", "game"]).ignore == ["game"]
        floored = audit(window, [dict(whole, gpu_foreign_pct=1)], args)
        assert floored["gpu_foreign_mean_pct"] == floored["gpu_foreign_max_pct"] == 0
        assert floored["ignored_gpu_mean_pct"] == 6
        assert audit(window, [whole], cli.parse_args(["--ignored-gpu-mean", "6"]))["verdict"] == "CLEAN"
        assert audit(window, [whole], cli.parse_args(["--ignored-gpu-mean", "5"]))["reasons"] == ["ambient_gpu"]
        for dt in (None, 0, -1, "2", True, math.nan, math.inf):
            assert overlap(dict(t=base + 1, dt=dt), window) == 1
        assert overlap(dict(t=base + 1), window) == 1

        # Enough rows do not imply enough readable time for each threshold sensor.
        covered = [dict(template, t=base + 1, dt=1), dict(template, t=base + 4, dt=3)]
        for sensor, missing in (("gpu", dict(gpu_ok=False)),
                                ("gpu", dict(gpu_foreign_pct=None)), ("load", dict(load=None)),
                                ("thermal", dict(thermal=None)), ("mem", dict(mem=None))):
            sparse = audit(window, [covered[0], dict(covered[1], **missing)], args)
            assert sparse["coverage_" + sensor] == sparse["coverage"] == .25
            assert sparse["verdict"] == "SUSPECT" and sparse["reasons"] == ["no_coverage"]
            assert all(sparse["coverage_" + other] == 1 for other in ("gpu", "load", "thermal", "mem")
                       if other != sensor)
            absent = audit(window, [dict(row, **missing) for row in covered], args)
            assert absent["coverage_" + sensor] == 0 and absent["reasons"] == ["no_coverage"]
        assert audit(window, covered[:1], args)["coverage"] == .25
        assert audit(window, covered, args)["coverage"] == 1

        # [0, 5] and [1, 6] leave four seconds unread, even with ten sample-seconds.
        first = dict(template, t=base + 5, dt=5, gpu_foreign_pct=1, gpu={"7": dict(name="game", pct=1)})
        second = dict(first, t=base + 6)
        overlapping = audit(runs[0], [first, second], args)
        assert all(overlapping["coverage_" + key] == .6 for key in overlapping["sensor_n"])
        assert overlapping["coverage"] == .6 and overlapping["reasons"] == ["no_coverage"]
        assert overlapping["verdict"] == "SUSPECT" and overlapping["top_foreign"]["mean_pct"] == 1
        joined = audit(runs[0], [first, dict(second, t=base + 10)], args)
        assert joined["coverage"] == 1 and joined["verdict"] == "CLEAN"

        # Arm means use readable overlap seconds, even with equal sample counts.
        arm_a = [audit(dict(window, t_end=base + dt),
                       [dict(template, t=base + dt, dt=dt, gpu_foreign_pct=pct)], args)
                 for dt, pct in ((1, 9), (3, 0))]
        arm_b = [audit(dict(window, arm="B"),
                       [dict(template, t=base + 4, dt=4, gpu_foreign_pct=2.25)], args)] * 2
        assert abba(arm_a + arm_b, args)[0]["gpu_gap"] == 0
        short = audit(window, [dict(template, t=base + 1, dt=1, gpu_foreign_pct=9)], args)
        assert abba([short, arm_a[1], *arm_b], args)[0]["gpu_gap"] == 0
        gap_block = [dict(row, gpu_foreign_mean_pct=3 if row["arm"] == "A" else 0)
                     for row in clean_block]
        assert abba(gap_block, args)[0]["reasons"] == "gpu_gap"

        # Adjacent daily filenames may use a different timezone; epochs decide.
        neighbor_dir = directory / "neighbors"
        neighbor_dir.mkdir()
        run_path.write_text(json.dumps(window) + "\n")
        for offset, subset in ((-1, partial[:4]), (1, partial[4:])):
            date = datetime.datetime.fromtimestamp(base).date() + datetime.timedelta(days=offset)
            (neighbor_dir / f"watch-{date:%Y%m%d}.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in subset))
        args.watch_dir = str(neighbor_dir)
        assert run_audit(args) == [weighted]
        args.watch_dir = temp
        log = directory / "lock.jsonl"
        log.write_text(json.dumps(dict(event="release", ts=base + 10, duration_s=10,
                                       owner="clean", pid=7)) + "\n")
        args.runs, args.gpulock, args.owner, args.since = None, str(log), "clean", base
        assert run_audit(args)[0]["verdict"] == "CLEAN"
        with log.open("a") as out:
            for kind, event, code in (("speed", "release", 0), ("shared", "release", 0),
                                      ("cpu", "refused_memory", 4), ("cpu", "release", 4),
                                      ("cpu", "acquire", None), ("cpu", "release", 4)):
                row = dict(event=event, ts=base + 10, duration_s=10, owner="clean", pid=7,
                           exit_code=code)
                row["class"] = kind
                print(json.dumps(row), file=out)
        assert [r.get("class", "gpu") for r in windows(args)] == ["gpu", "speed", "shared"]
        args.include_cpu = True
        assert [r.get("class", "gpu") for r in windows(args)] == ["gpu", "speed", "shared", "cpu"]
    print("measure_audit selftest: OK (thresholds, ignored GPU, overlap, coverage, weighted means, ABBA, daily files, gpulock)")
    return 0


def main():
    cli = parser()
    args = cli.parse_args()
    if args.selftest:
        return selftest()
    if not args.runs and not args.gpulock:
        cli.error("choose --runs or --gpulock")
    for key in ("gpu_mean", "gpu_max", "ignored_gpu_mean", "load_max", "thermal_max", "mem_pressure",
                "min_coverage", "abba_gpu_gap"):
        if not math.isfinite(getattr(args, key)) or getattr(args, key) < 0:
            cli.error("thresholds must be finite and nonnegative")
    results = run_audit(args)
    display(results, args, sys.stderr if args.json == "-" else sys.stdout)
    if args.json:
        if args.json == "-":
            for row in results:
                print(json.dumps(row, ensure_ascii=False, allow_nan=False))
        else:
            with pathlib.Path(args.json).expanduser().open("w", encoding="utf-8") as handle:
                for row in results:
                    handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as error:
        print(f"measure_audit: {error}", file=sys.stderr)
        raise SystemExit(1)
