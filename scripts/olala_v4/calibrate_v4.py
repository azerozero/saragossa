"""Freeze development-only f32 noise estimates for build_v4.py.

    calibrate_v4.py SOURCES CAL --pilot PILOT [--pilot OLD] [--prepare-only]

CAL/manifest.json is an exclusion manifest for --exclude CAL, never a judge
corpus. The plan is sealed before loading T. Restart the same command after
interruption. Only complete prompt summaries survive, not model-sized dumps.

T uses export_v4 unchanged. The second CPU pass splits each f32 linear dot
product at K//2 and adds the two f32 partials. This forces a different BLAS
reduction tree even when changing thread counts would be bit-identical.
Both passes start with an empty cache, retain upstream bf16 casts, disable
TF32 and use T's exact prefixes. No candidate logits or Rust oracle enter.
"""

import argparse
from contextlib import contextmanager
import hashlib
import math
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_v4 as build
from common import (MODEL, PINS, PLAIN_LIMIT, REVISION, TORCH_THREADS, VERSIONS, VOCAB, digest,
                    encoded, ids_bytes, parse, require, seal, sha, torch_prefill, unseal, validate_ids)
from export_v4 import ENV, export_one, load_step, read_shard, rows_for
from fetch_sources_v4 import visible
from judge_v4 import logp


# One additional independent document per domain and subset. The last
# scored prefix of the longest case in each subset is exactly 32,768.
LONG = {
    "floors": {"prose": 31745, "code": 8192, "chat": 4096, "tools": 4096},
    "margin": {"code": 31745, "prose": 4096, "tools": 8192, "chat": 4096},
}
METHOD = "pytorch-cpu-f32-linear-split-k-halves-v1"


def overlaps(prompt, previous):
    return any(prompt[:len(old)] == old[:len(prompt)] for old in previous)


def development_prompts(v3, pilots, sources, tokenizer):
    excluded, used, _ = build.exclusions(v3, pilots, tokenizer)
    pilot_ids = {tuple(p["prompt"]) for m in pilots for p in m["prompts"].values()}
    cases = parse(v3.read_bytes())["cases"]
    # Keep related excerpts of the same v3 document on one side. Reserve
    # every fifth ordinary prompt in digest order for the gap statistic.
    ordinary = sorted(digest(ids_bytes(c["ids"])) for c in cases
                      if not c["name"].startswith("long_"))
    margin = set(ordinary[::5])
    prompts = {}
    for i, c in enumerate(cases):
        ids = c["ids"]
        validate_ids(ids, len(ids), VOCAB)
        mark = digest(ids_bytes(ids))
        require(len(ids) >= 2 and not overlaps(tuple(ids), pilot_ids) and mark not in used,
                "v3 prompt overlaps the pilot")
        prompts[f"v3-{i:03d}"] = dict(prompt=ids, rows=128, forced=[], stratum="v3-greedy",
                                     subset="margin" if mark in margin else "floors",
                                     fingerprints=[mark])
        used.add(mark)

    pools = build.records(sources, tokenizer)
    # Shortest fit preserves scarce long documents for later designs.
    slots = [(p, subset, domain) for subset, lengths in LONG.items()
             for domain, p in lengths.items()]
    for p, subset, domain in sorted(slots, reverse=True):
        rows = 1024 if p == 31745 else 128
        count = p + rows - 1
        for ids, marks in sorted(pools[domain], key=lambda item: (len(item[0]), item[1])):
            if len(ids) < count or used.intersection(marks):
                continue
            prefix = tuple(ids[:p])
            if overlaps(prefix, excluded):
                continue
            text = tokenizer.decode(ids[:p], skip_special_tokens=False)
            fingerprints = marks + [build.normalized(text)]
            if not visible(domain, text) or used.intersection(fingerprints):
                continue
            used.update(fingerprints)
            excluded.add(prefix)
            prompts[f"long-{subset}-{domain}"] = dict(
                prompt=ids[:p], forced=ids[p:count], rows=rows, fingerprints=fingerprints,
                stratum=f"{domain}-independent", subset=subset)
            break
        else:
            raise ValueError(f"{subset}: no disjoint {domain} source for {count} tokens")
    return prompts


def prepare(args):
    from tokenizers import Tokenizer

    tok = args.model / "tokenizer.json"
    require(sha(tok) == PINS[tok.name], "wrong tokenizer")
    source_sha = sha(args.sources)
    pilots, keys = [], []
    for root in args.pilot:
        # Older pilot script hashes are valid only as exclusions.
        m = unseal(root / "manifest.json")
        require(m["format"] == "olala-v4" and m["split"] == "pilot" and
                m["revision"] == REVISION and m["pins"] == PINS and m["vocab"] == VOCAB and
                m["v3_sha256"] == build.V3_SHA and m["prompts"] and
                all(case["fingerprints"] for case in m["prompts"].values()),
                "expected an intact v4 development pilot")
        pilots.append(m)
        keys.append(digest(encoded(m)))
    prompts = development_prompts(args.v3, pilots, args.sources, Tokenizer.from_file(str(tok)))
    require(sha(args.sources) == source_sha and sha(args.v3) == build.V3_SHA,
            "development inputs changed during selection")
    scripts = {name: sha(Path(__file__).with_name(name)) for name in
               ("build_v4.py", "calibrate_v4.py", "common.py", "export_v4.py",
                "fetch_sources_v4.py", "judge_v4.py")}
    plan = dict(format="olala-v4", split="calibration", prompts=prompts, tasks={},
                revision=REVISION, pins=PINS, vocab=VOCAB, v3_sha256=build.V3_SHA,
                sources_sha256=source_sha, excluded=keys, prefill=PLAIN_LIMIT, method=METHOD,
                torch_prefill=torch_prefill(), versions=VERSIONS, env=ENV, tf32=False,
                threads=TORCH_THREADS, scripts=scripts)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "manifest.json"
    if path.exists():
        require(encoded(unseal(path)) == encoded(plan), "calibration plan changed")
    else:
        seal(path, plan)
    return plan, digest(encoded(plan))


@contextmanager
def split_linear(functional, f32):
    linear = functional.linear

    def split(input, weight, bias=None):
        if input.dtype != f32 or weight.dtype != f32 or weight.ndim != 2 or weight.shape[1] < 2:
            return linear(input, weight, bias)
        k = weight.shape[1] // 2
        result = linear(input[..., :k], weight[:, :k]) + linear(input[..., k:], weight[:, k:])
        return result if bias is None else result + bias

    # Scoped to the independent pass in this single-process exporter.
    functional.linear = split
    try:
        yield
    finally:
        functional.linear = linear


def observation(truth, reference, subset):
    """Keep T's two token identities and their order even after a rank flip."""
    require(truth.shape == reference.shape and truth.ndim == 1 and len(truth) >= 2 and
            np.isfinite(truth).all() and np.isfinite(reference).all(), "invalid reference row")
    if subset == "margin":
        t = truth.astype(np.float64)
        a = t.argmax()
        t[a] = -np.inf
        b = t.argmax()
        return abs((float(truth[a]) - float(truth[b])) -
                   (float(reference[a]) - float(reference[b])))
    require(subset == "floors", "unknown calibration subset")
    lt, lr = logp(truth[None, :]), logp(reference[None, :])
    kl = float((np.exp(lt) * (lt - lr)).sum())
    require(math.isfinite(kl) and kl >= -1e-10, "invalid KL")
    return max(0., kl)


def compare(folder, case, key, bound, vocab, step, perturbation):
    inputs = case, key, bound, vocab
    export_one(folder, *inputs, step)
    ids, truth, meta = read_shard(folder, *inputs)
    values, ref_hash = [], hashlib.sha256()
    prompt = case["prompt"]
    with perturbation:
        other = rows_for(step, prompt, ids[len(prompt):], case["rows"], bound, vocab)
        for t, (r, _) in zip(truth, other, strict=True):
            values.append(observation(t, r, case["subset"]))
            ref_hash.update(r.tobytes())
    return dict(manifest_sha256=key, ids_sha256=meta["ids_sha256"], truth_sha256=meta["sha256"],
                reference_sha256=ref_hash.hexdigest(), subset=case["subset"], values=values)


def estimates(prompts, results):
    require(prompts.keys() == results.keys(), "incomplete calibration")
    means, tails, gaps = [], [], []
    for name, case in prompts.items():
        result = results[name]
        v = np.asarray(result["values"], dtype=np.float64)
        require(case["subset"] == result["subset"] and v.shape == (case["rows"],)
                and np.isfinite(v).all() and (v >= 0).all(), "invalid calibration sample")
        if case["subset"] == "floors":
            means.append(v.mean())
            tails.append(np.quantile(v, .99))
        else:
            require(case["subset"] == "margin", "unknown calibration subset")
            gaps.extend(v)
    require(means and gaps, "missing calibration subset")
    values = dict(mean_floor=float(np.quantile(means, .99)),
                  p99_floor=float(np.quantile(tails, .99)),
                  margin=float(np.quantile(gaps, .999)))
    require(all(math.isfinite(x) and x > 0 for x in values.values()),
            "non-positive calibration estimate, no freeze")
    return dict(values, floor_prompts=len(means), margin_rows=len(gaps))


def run(out, model, plan, key):
    dest = out / "calibration.json"
    require(not dest.exists(), "calibration already frozen")
    samples = out / "samples"
    samples.mkdir(exist_ok=True)
    results = {}
    step = None
    for name, case in sorted(plan["prompts"].items()):
        start = time.monotonic()
        path = samples / f"{name}.json"
        if not path.exists():
            if step is None:
                step = load_step(model, "f32")
                import torch
            with tempfile.TemporaryDirectory(dir=out) as tmp:
                sample = compare(Path(tmp) / "T", case, key, plan["prefill"], plan["vocab"],
                                 step, split_linear(torch.nn.functional, torch.float32))
            seal(path, dict(sample, name=name))
        sample = unseal(path)
        require(sample["name"] == name and sample["manifest_sha256"] == key, "stale sample")
        results[name] = sample
        print(name, case["subset"], round(time.monotonic() - start, 2), "s", flush=True)
    report = dict(estimates(plan["prompts"], results), method=METHOD, manifest_sha256=key,
                  samples_sha256=digest(encoded(results)), quantile_method="linear")
    seal(dest, report)
    print(encoded(report).decode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--pilot", type=Path, action="append", required=True)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--v3", type=Path, default=MODEL.parent / "goldens/corpus-v3/greedy.json")
    parser.add_argument("--prepare-only", action="store_true", help="seal selection without inference")
    args = parser.parse_args()
    plan, key = prepare(args)
    print(len(plan["prompts"]), "development prompts, sha256", key, flush=True)
    if not args.prepare_only:
        run(args.out, args.model, plan, key)


if __name__ == "__main__":
    main()
