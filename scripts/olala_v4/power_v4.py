"""Plan independent units from a paired development run before opening the hold-out."""

import argparse
import math
from pathlib import Path
from statistics import mean, stdev
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (ABSOLUTE, EXCESS, LOSS, digest, encoded, manifest, protocol, require, seal,
                    sha, unseal, validate_manifest)
from downstream_v4 import MAX_TOKENS, REASONING_EFFORT, task_key
from group_sequential import ALPHA, FIXED_DRIFT, POWER, schedule

# The preceding development protocol used identical numerical paths. Its
# generation scores are never inputs to this design.
KL_PROTOCOL = "9db170809217f134fffe2a6b9d174a8593de5a2d6c3a26194c2f3c5c2d0878ca"


def needed(sd, expected, limit):
    require(math.isfinite(sd) and sd > 0 and math.isfinite(expected) and expected < limit,
            f"no finite design for SD {sd}, expected {expected}, cap {limit}")
    return math.ceil((FIXED_DRIFT * sd / (limit - expected)) ** 2)


def design(paired_sd, delta, absolute_sd, absolute, discordance, loss):
    require(0 <= absolute and abs(loss) <= discordance <= 1, "invalid pilot assumptions")
    fixed = needed(paired_sd, delta, EXCESS)
    cap = needed(absolute_sd, absolute, ABSOLUTE)
    downstream = needed(math.sqrt(discordance - loss ** 2), loss, LOSS)
    # Length quotas are fixed, so the information times change with total N.
    prompts = max(256, 8 * math.ceil(max(fixed, cap) / 8))
    while True:
        sequential = schedule(prompts)
        primary = math.ceil((sequential["drift"] * paired_sd / (EXCESS - delta)) ** 2)
        if primary <= prompts:
            break
        prompts = 8 * math.ceil(primary / 8)
    return dict(paired_sd=paired_sd, delta=delta, absolute_sd=absolute_sd, absolute=absolute,
                discordance=discordance, loss=loss, alpha=ALPHA, power=POWER,
                primary_fixed_n=fixed, primary_n=primary, absolute_n=cap, downstream_n=downstream,
                prompts=prompts, sequential=sequential,
                tasks=200 * math.ceil(downstream / 200))


def prompt_stats(prompts):
    """Each independent prompt contributes one paired mean, regardless of row count."""
    require(all("E" in p and "X" in p for p in prompts.values()),
            "power requires paired E/X prompts; rerun judge_v4.py with --candidate-arm X")
    require(len(prompts) >= 2, "power requires at least two paired prompts")
    x = [p["X"]["mean"] for p in prompts.values()]
    diff = [p["X"]["mean"] - p["E"]["mean"] for p in prompts.values()]
    return dict(n=len(x), paired_sd=stdev(diff), absolute_sd=stdev(x),
                delta=mean(diff), absolute=mean(x))


def previous_kl_pilot(root, pilot):
    old = unseal(root / "manifest.json")
    current = protocol()
    require(digest(encoded(old["protocol"])) == KL_PROTOCOL, "unknown KL pilot protocol")
    for name in ("group_sequential.py", "sequential_v4.py"):
        del current["scripts"][name]
    for name in ("downstream_v4.py", "power_v4.py", "replay_v4.py"):
        current["scripts"][name] = old["protocol"]["scripts"][name]
    require(encoded(current) == encoded(old["protocol"]), "numerical KL paths changed")

    def comparable(m):
        tasks = {k: [t["kind"], task_key(t["request"]), t["answer"]] for k, t in m["tasks"].items()}
        return encoded(dict(m, tasks=tasks, protocol=None))

    require(comparable(old) == comparable(pilot), "KL pilot inputs or binaries changed")
    return old, digest(encoded(old))


def long_stats(corpus, path, pilot, pilot_key, calibration):
    m = unseal(corpus / "manifest.json")
    key = digest(encoded(m))
    require(m["protocol"] == pilot["protocol"], "different long development protocol")
    # Validate structure under today's rules after matching the exact pilot
    # protocol above. Keep the original digest for all report comparisons.
    validate_manifest(dict(m, protocol=protocol()))
    report = unseal(path)
    require(m["split"] == report["split"] == "long-dev" and m["pilot_sha256"] == pilot_key
            and m["binaries"] == pilot["binaries"] and report["manifest_sha256"] == key
            and m["calibration"] == report["calibration"] == calibration,
            "wrong long development run")
    prompts = report["prompts"]
    require(prompts.keys() == m["prompts"].keys() and
            all(p["sha256"]["T"] == m["prompts"][name]["truth_sha256"]
                for name, p in prompts.items()), "incomplete or changed long development pairs")
    stats = prompt_stats(prompts)
    require(stats == report["long_dev"], "inconsistent long development statistics")
    return dict(stats, manifest_sha256=key, report_sha256=digest(encoded(report)),
                calibration_manifest_sha256=m["calibration_manifest_sha256"],
                calibration_sha256=calibration["sha256"])


def pilot_design(kl, downstream, m, key, args):
    evidence = {}
    pilot, kl_key = m, key
    if getattr(args, "kl_pilot", None):
        pilot, kl_key = previous_kl_pilot(args.kl_pilot, m)
        evidence["kl_pilot_sha256"] = kl_key
    require(kl["split"] == downstream["split"] == "pilot" and "candidate_arm" not in kl
            and kl["manifest_sha256"] == kl_key and downstream["manifest_sha256"] == key,
            "wrong paired development reports")
    require(set(kl["prompts"]) == set(m["prompts"]) and
            set(downstream["tasks"]) == set(m["tasks"]), "missing pilot observations")
    short = prompt_stats(kl["prompts"])
    scores = list(downstream["tasks"].values())
    require(scores, "power requires nonempty downstream tasks")
    discordance = sum(t["E"] != t["X"] for t in scores) / len(scores)
    # Use conservative planning floors when a small pilot sees very few events.
    delta = short["delta"] if args.delta is None else args.delta
    absolute = short["absolute"] if args.absolute is None else args.absolute
    paired_sd = max(args.min_paired_sd, short["paired_sd"])
    absolute_sd = max(args.min_absolute_sd, short["absolute_sd"])
    if getattr(args, "long_dev", None):
        long = long_stats(*args.long_dev, pilot, kl_key, kl["calibration"])
        paired_sd = max(paired_sd, long["paired_sd"])
        absolute_sd = max(absolute_sd, long["absolute_sd"])
        evidence.update(short_dev=short, long_dev=long)
    return dict(design(paired_sd, delta, absolute_sd, absolute,
                       max(args.min_discordance, discordance), args.loss), **evidence)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("kl", type=Path)
    parser.add_argument("downstream", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--kl-pilot", type=Path,
                        help="reuse only the preceding protocol's matching development KL reports")
    parser.add_argument("--long-dev", nargs=2, type=Path, metavar=("CORPUS", "REPORT"),
                        help="also floor both SDs at the independent long-prompt estimates")
    parser.add_argument("--delta", type=float, help="expected excess KL (default pilot mean)")
    parser.add_argument("--absolute", type=float, help="expected KL of X (default pilot mean)")
    parser.add_argument("--loss", type=float, default=0.0, help="expected E minus X accuracy")
    parser.add_argument("--min-paired-sd", type=float, default=0)
    parser.add_argument("--min-absolute-sd", type=float, default=0)
    parser.add_argument("--min-discordance", type=float, default=0.05)
    args = parser.parse_args()
    m, key = manifest(args.pilot)
    require(m["split"] == "pilot", "cannot size from hold-out")
    downstream = unseal(args.downstream)
    require(downstream.get("reasoning_effort") == REASONING_EFFORT
            and downstream.get("max_tokens") == MAX_TOKENS, "wrong downstream protocol")
    result = pilot_design(unseal(args.kl), downstream, m, key, args)
    result.update(pilot_sha256=key, kl_sha256=sha(args.kl), downstream_sha256=sha(args.downstream))
    seal(args.out, result)
    print(encoded(result).decode())


if __name__ == "__main__":
    main()
