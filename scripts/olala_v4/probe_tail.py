"""Qualify the full f32 prefill on development IDs without writing shards.

    probe_tail.py CAL --tokens 6144
    probe_tail.py CAL --tokens 32768 --timing-only

Each arm runs in a fresh process. Times exclude model load, peak RSS includes
it. Compare row zero and up to two identical teacher-forced decode inputs.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import multiprocessing
from pathlib import Path
import resource
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibrate_v4 import observation
from common import (CONTEXT, MODEL, PINS, PLAIN_LIMIT, REVISION, VOCAB, digest, encoded,
                    ids_bytes, require, torch_prefill, unseal, validate_ids)
from export_v4 import MAX_EAGER_PROBE, load_step


def inputs(plan, name, tokens, timing_only):
    # Older plans are usable only as a source of pinned development IDs.
    require(plan["format"] == "olala-v4" and plan["split"] in ("calibration", "pilot")
            and plan["revision"] == REVISION and plan["pins"] == PINS and plan["vocab"] == VOCAB
            and name in plan["prompts"], "expected a pinned development case")
    require(PLAIN_LIMIT < tokens <= (CONTEXT if timing_only else MAX_EAGER_PROBE),
            "compare at 4097..8192 tokens or use --timing-only up to 32768")
    case = plan["prompts"][name]
    # The longest independent case supplies 31745 + 1023 real source IDs.
    ids = (case["prompt"] + case["forced"])[:min(tokens + 2, CONTEXT)]
    require(len(ids) >= tokens, "development case too short")
    validate_ids(ids, len(ids), VOCAB)
    return ids[:tokens], ids[tokens:]


def measure(step, mode, prompt, forced, vocab):
    n = len(prompt)
    first = PLAIN_LIMIT if mode == "single" else n
    start = time.perf_counter()
    logits, cache = step(prompt[:first], 0, None)
    middle = time.perf_counter()
    for pos in range(first, n):
        logits, cache = step([prompt[pos]], pos, cache)
    end = time.perf_counter()
    rows = [logits.copy()]
    for pos, token in enumerate(forced, n):
        logits, cache = step([token], pos, cache)
        rows.append(logits.copy())
    finish = time.perf_counter()
    data = np.stack(rows)
    require(data.shape == (1 + len(forced), vocab) and np.isfinite(data).all(),
            f"invalid {mode} logits")
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    stats = dict(first_call_tokens=first, first_call_s=middle - start,
                 tail_s=end - middle if first < n else 0., prompt_s=end - start,
                 decode_s=finish - end if forced else 0., decode_tokens=len(forced),
                 peak_rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
                 logits_sha256=digest(data.astype("<f4").tobytes()))
    return stats, data


def worker(model, mode, prompt, forced):
    # Keep upstream import messages out of the machine-readable report.
    with redirect_stdout(sys.stderr):
        step = load_step(model, "f32", plain_eager=mode == "eager")
    return measure(step, mode, prompt, forced, VOCAB)


def compare(reference, blocked, tokens):
    return [dict(tokens=tokens + i, kl=observation(a, b, "floors"),
                 max_abs=float(np.abs(a.astype(np.float64) - b).max()),
                 same_top1=bool(a.argmax() == b.argmax()), bit_equal=a.tobytes() == b.tobytes())
            for i, (a, b) in enumerate(zip(reference, blocked, strict=True))]


def probe(model, prompt, forced, timing_only):
    report = dict(tokens=len(prompt), torch_prefill=torch_prefill(),
                  ids_sha256=digest(ids_bytes(prompt + forced)), runs={}, comparisons={})
    # ru_maxrss is a lifetime high-water mark. Never reuse a worker between arms.
    modes = ("blocked",) if timing_only else ("blocked", "eager", "single")
    for mode in modes:
        with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
            stats, rows = pool.submit(worker, model, mode, prompt, forced).result()
        report["runs"][mode] = stats
        if mode == "blocked":
            blocked = rows
        else:
            metrics = compare(rows, blocked, len(prompt))
            report["comparisons"][mode + "_to_blocked"] = dict(
                rows=metrics, prompt_speedup=stats["prompt_s"] / report["runs"]["blocked"]["prompt_s"])
            print(mode + "_to_blocked", encoded(metrics).decode(), file=sys.stderr, flush=True)
        print(mode, encoded(stats).decode(), file=sys.stderr, flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--case", default="long-floors-prose")
    parser.add_argument("--tokens", type=int, default=6144)
    parser.add_argument("--timing-only", action="store_true", help="blocked only, safe up to 32k")
    parser.add_argument("--model", type=Path, default=MODEL)
    args = parser.parse_args()
    prompt, forced = inputs(unseal(args.corpus / "manifest.json"), args.case, args.tokens,
                            args.timing_only)
    report = probe(args.model, prompt, forced, args.timing_only)
    print(encoded(dict(report, case=args.case, revision=REVISION)).decode())


if __name__ == "__main__":
    main()
