"""Plan independent units from a paired development run before opening the hold-out."""

import argparse
import math
from pathlib import Path
from statistics import NormalDist, mean, stdev
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ABSOLUTE, EXCESS, LOSS, encoded, manifest, require, seal, sha, unseal

Z = NormalDist().inv_cdf(0.95) + NormalDist().inv_cdf(0.8)


def needed(sd, expected, limit):
    require(math.isfinite(sd) and sd > 0 and math.isfinite(expected) and expected < limit,
            f"no finite design for SD {sd}, expected {expected}, cap {limit}")
    return math.ceil((Z * sd / (limit - expected)) ** 2)


def design(paired_sd, delta, absolute_sd, absolute, discordance, loss):
    require(0 <= absolute and abs(loss) <= discordance <= 1, "invalid pilot assumptions")
    primary = needed(paired_sd, delta, EXCESS)
    cap = needed(absolute_sd, absolute, ABSOLUTE)
    downstream = needed(math.sqrt(discordance - loss ** 2), loss, LOSS)
    return dict(paired_sd=paired_sd, delta=delta, absolute_sd=absolute_sd, absolute=absolute,
                discordance=discordance, loss=loss, alpha=0.05, power=0.8,
                primary_n=primary, absolute_n=cap, downstream_n=downstream,
                prompts=max(256, 8 * math.ceil(max(primary, cap) / 8)),
                tasks=200 * math.ceil(downstream / 200))


def pilot_design(kl, downstream, m, key, args):
    for report in (kl, downstream):
        require(report["split"] == "pilot" and report["manifest_sha256"] == key,
                "power requires paired development reports from the same pilot")
    require(set(kl["prompts"]) == set(m["prompts"]) and
            set(downstream["tasks"]) == set(m["tasks"]), "missing pilot observations")
    pairs = list(kl["prompts"].values())
    x = [p["X"]["mean"] for p in pairs]
    diff = [p["X"]["mean"] - p["E"]["mean"] for p in pairs]
    scores = list(downstream["tasks"].values())
    discordance = sum(t["E"] != t["X"] for t in scores) / len(scores)
    # Use conservative planning floors when a small pilot sees very few events.
    delta = mean(diff) if args.delta is None else args.delta
    absolute = mean(x) if args.absolute is None else args.absolute
    return design(max(args.min_paired_sd, stdev(diff)), delta,
                  max(args.min_absolute_sd, stdev(x)), absolute,
                  max(args.min_discordance, discordance), args.loss)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("kl", type=Path)
    parser.add_argument("downstream", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--delta", type=float, help="expected excess KL (default pilot mean)")
    parser.add_argument("--absolute", type=float, help="expected KL of X (default pilot mean)")
    parser.add_argument("--loss", type=float, default=0.0, help="expected E minus X accuracy")
    parser.add_argument("--min-paired-sd", type=float, default=0)
    parser.add_argument("--min-absolute-sd", type=float, default=0)
    parser.add_argument("--min-discordance", type=float, default=0.05)
    args = parser.parse_args()
    m, key = manifest(args.pilot)
    require(m["split"] == "pilot", "cannot size from hold-out")
    result = pilot_design(unseal(args.kl), unseal(args.downstream), m, key, args)
    result.update(pilot_sha256=key, kl_sha256=sha(args.kl), downstream_sha256=sha(args.downstream))
    seal(args.out, result)
    print(encoded(result).decode())


if __name__ == "__main__":
    main()
