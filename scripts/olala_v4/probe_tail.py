"""Time cached f32 tails on a development prefix, without writing any shards.

    probe_tail.py CAL --case long-floors-prose --tokens 4610

Compare full-vocabulary logits at each chunk end, including scored row zero.
Each run gets a fresh prefill. Model loading is excluded from both timings.
"""

import argparse
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibrate_v4 import observation
from common import (MODEL, PINS, REVISION, TAIL_CHUNK, VOCAB, encoded, require, unseal,
                    validate_ids)
from export_v4 import load_step, rows_for


def compare(step, prompt, bound, vocab):
    require(2 <= bound <= 4096 and bound + 2 <= len(prompt) <= 32768,
            "need at least two tail tokens within the v4 context")

    def run(chunk):
        samples = {}
        times = dict(prefill_s=0., tail_s=0.)

        def timed(ids, offset, cache):
            start = time.perf_counter()
            logits, cache = step(ids, offset, cache)
            times["tail_s" if offset else "prefill_s"] += time.perf_counter() - start
            end = offset + len(ids)
            if end == len(prompt) or (end - bound) % TAIL_CHUNK == 0:
                samples[end] = logits.copy()
            return logits, cache

        next(rows_for(timed, prompt, None, 1, bound, vocab, tail_chunk=chunk))
        return samples, times

    single, baseline = run(1)
    chunked, candidate = run(TAIL_CHUNK)
    require(single.keys() == chunked.keys() and np.array_equal(single[bound], chunked[bound]),
            "different prefill logits or missing chunk boundaries")
    metrics = [dict(tokens=end, max_abs=float(np.abs(a.astype(np.float64) - chunked[end]).max()),
                    kl_single_to_chunked=observation(a, chunked[end], "floors"))
               for end, a in single.items() if end > bound]
    return dict(prefill=bound, tail_chunk=TAIL_CHUNK, single=baseline, chunked=candidate,
                tail_speedup=baseline["tail_s"] / candidate["tail_s"], boundaries=metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--case", default="long-floors-prose")
    parser.add_argument("--tokens", type=int, default=4610)
    parser.add_argument("--model", type=Path, default=MODEL)
    args = parser.parse_args()
    # Older calibration plans are usable here only as a source of prompt IDs.
    plan = unseal(args.corpus / "manifest.json")
    require(plan["format"] == "olala-v4" and plan["split"] in ("calibration", "pilot")
            and plan["revision"] == REVISION and plan["pins"] == PINS and plan["vocab"] == VOCAB
            and args.case in plan["prompts"], "expected a pinned development case")
    prompt = plan["prompts"][args.case]["prompt"][:args.tokens]
    validate_ids(prompt, args.tokens, VOCAB)
    bound = plan["prefill"]
    require(2 <= bound <= 4096 and bound + 2 <= args.tokens <= 32768, "invalid prefill or tail")
    report = compare(load_step(args.model, "f32"), prompt, bound, VOCAB)
    print(encoded(dict(report, case=args.case, tokens=args.tokens)).decode())


if __name__ == "__main__":
    main()
