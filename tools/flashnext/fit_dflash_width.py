"""Fit Qwen4 DFlash agreement on a fixed-eight calibration trace.

Usage: python3 -I -B tools/flashnext/fit_dflash_width.py calib.jsonl
Replay keeps the recorded cycle boundaries. It estimates throughput only.
"""

import argparse
import json
import math
import statistics
from pathlib import Path


def read_requests(path):
    groups = []
    with path.open(encoding="utf-8") as trace:
        for line_no, line in enumerate(trace, 1):
            row = json.loads(line)
            if row["cycle"] == 1:
                groups.append([])
            gaps, accepted, width = row["gaps"], row["accepted"], row["width"]
            if (
                not groups
                or not 1 <= width <= 8
                or len(gaps) != width - 1
                or not 0 <= accepted < width
                or any(not math.isfinite(g) or g < 0 for g in gaps)
            ):
                raise ValueError(f"expected a fixed-eight trace at line {line_no}")
            if width == 8:  # Exclude budget-limited tails.
                groups[-1].append((gaps, accepted))
    if len(groups) < 2 or not all(groups):
        raise ValueError("need at least two requests, each with full cycles")
    return groups


def fit(groups):
    # Condition on reaching each proposal. Suffixes after a mismatch are unseen.
    samples = [
        (gap, i < accepted)
        for group in groups
        for gaps, accepted in group
        for i, gap in enumerate(gaps[: accepted + 1])
    ]
    a, b = 0.0, 0.5
    for _ in range(12):  # Newton steps for logistic maximum likelihood.
        da = db = aa = ab = bb = 0.0
        for gap, match in samples:
            p = 1 / (1 + math.exp(-a - b * gap))
            w = p * (1 - p)
            da += match - p
            db += gap * (match - p)
            aa += w
            ab += gap * w
            bb += gap * gap * w
        det = aa * bb - ab * ab
        if det <= 0:
            raise ValueError("singular fit, check calibration coverage")
        a += (bb * da - ab * db) / det
        b += (aa * db - ab * da) / det
    return a, b


def cycle_ms(rows):
    return 5.76 + 11.3 + 2.26 * rows


def replay(group, coefficients, widths):
    a, b = coefficients
    tokens = elapsed = 0
    for gaps, accepted in group:
        reach = [1.0]  # The anchor always commits.
        for gap in gaps:
            reach.append(reach[-1] / (1 + math.exp(-a - b * gap)))
        rows = max(widths, key=lambda k: sum(reach[:k]) / cycle_ms(k))
        tokens += min(rows, accepted + 1)
        elapsed += cycle_ms(rows)
    return 1000 * tokens / elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    groups = read_requests(parser.parse_args().trace)
    a, b = fit(groups)
    print(f"{len(groups)} requests, {sum(map(len, groups))} full cycles")
    print(f"intercept={a:.12f} slope={b:.12f}")
    ratios = []
    for i, held_out in enumerate(groups):
        train = groups[:i] + groups[i + 1 :]
        baseline = replay(held_out, (0.0, 0.5), (4, 8))
        candidate = replay(held_out, fit(train), range(2, 9))
        ratios.append(candidate / baseline)
    wins = sum(r > 1 for r in ratios)
    gain = statistics.geometric_mean(ratios) - 1
    print(
        f"Leave-one-request-out vs DF04: {wins}/{len(groups)} improved, "
        f"{gain:+.2%} modeled geometric mean, worst {min(ratios) - 1:+.2%}"
    )


if __name__ == "__main__":
    main()
