"""Full-distribution Olala v4 gates, adapted from the Qwen4 held-out evaluator.

    judge_v4.py CORPUS T E X REPORT [--upstream BF16 --fork FORK]

FORK/<case>/fork-tf-logits.f32 uses the same little-endian f32 format
and .json keys as Metal, source "llama.cpp", compute_dtype "bf16".
Controls are descriptive only. Both are required for a sealed report.
"""

import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (ABSOLUTE, ARMS, BOOT_SEED, DRAWS, EXCESS, bootstrap, encoded,
                    manifest, require, seal, unseal)
from export_v4 import read_logits, read_shard

METAL_FILE = "metal-tf-logits.f32"


def metal(folder, ids, rows, vocab, arm):
    expected = dict(source="saragossa", fast=ARMS[arm], quant=0, state_mode="upstream", chunk=256)
    data, meta = read_logits(folder / METAL_FILE, ids, rows, vocab, "f32", expected)
    enabled = set(ARMS[arm].split(","))
    flags = {name: name in enabled for name in ARMS["X"].split(",")}
    flags["reductions"] = False
    flags["attention_tiled"] = "precise" if "attention_tiled" in enabled else None
    require(encoded(meta["resolved"]) == encoded(flags), f"{folder}: lever mismatch")
    tiled = ("tiled_attention_steel", "tiled_attention_nax")
    phases = ("dispatches", "prefill_dispatches", "decode_dispatches")
    require(all(isinstance(meta.get(p), dict) for p in phases), f"{folder}: missing dispatches")
    for name in ("linear_nax", "tiled_scan", "grouped_products", *tiled):
        counts = [meta[phase].get(name) for phase in phases]
        total, prefill, decode = counts
        require(all(type(n) is int and n >= 0 for n in counts) and total == prefill + decode,
                f"{folder}: invalid counter {name}")
        if name in tiled:
            require(decode == 0, f"{folder}: tiled attention in decode")
    dispatched = any(meta["dispatches"][name] for name in tiled)
    prompt_len = len(ids) - rows + 1
    require(dispatched == ("attention_tiled" in enabled and prompt_len > 1),
            f"{folder}: tiled attention dispatch mismatch")
    return data, meta


def logp(x):
    x = x.astype(np.float64)
    x -= x.max(axis=1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=1, keepdims=True))


def measure(truth, arms, calibration):
    """Stream vocabulary blocks to bound workspace even for 1,024 scored rows."""
    require(truth.ndim == 2 and truth.shape[1] >= 2 and
            all(a.shape == truth.shape for a in arms.values()), "unpaired shapes")
    kl = {a: np.empty(len(truth), dtype=np.float64) for a in arms}
    flips = dict.fromkeys(arms, 0)
    count = 0
    for start in range(0, len(truth), 8):
        sl = slice(start, start + 8)
        raw = truth[sl].astype(np.float64)
        lt = logp(raw)
        prob = np.exp(lt)
        best = raw.argmax(axis=1)
        top2 = np.partition(raw, -2, axis=1)[:, -2:]
        decisive = (top2[:, 1] - top2[:, 0]) > calibration["margin"]
        count += int(decisive.sum())
        for arm, values in arms.items():
            batch = values[sl]
            diff = (prob * (lt - logp(batch))).sum(axis=1)
            require(np.isfinite(diff).all() and (diff >= -1e-10).all(), "invalid KL")
            kl[arm][sl] = np.maximum(0, diff)
            flips[arm] += int(((batch.argmax(axis=1) != best) & decisive).sum())
    result = {a: dict(mean=float(v.mean()), p99=float(np.quantile(v, .99)), flips=flips[a])
              for a, v in kl.items()}
    for stat in ("mean", "p99"):
        limit = 2 * max(result["E"][stat], calibration[stat + "_floor"])
        result[stat + "_pass"] = result["X"][stat] <= limit
    result["decisive_rows"] = count
    return result


def gates(prompts):
    sample, groups = [], []
    for _, p in sorted(prompts.items()):
        x, e = p["X"]["mean"], p["E"]["mean"]
        sample.append([x - e, x, e])
        groups.append(p["stratum"])
    (delta, kx, ke), (excess_ub, absolute_ub, _) = bootstrap(sample, groups)
    flips = {a: sum(p[a]["flips"] for p in prompts.values()) for a in ARMS}
    failures = {s: [name for name, p in prompts.items() if not p[s + "_pass"]]
                for s in ("mean", "p99")}
    checks = dict(primary=excess_ub <= EXCESS, absolute=absolute_ub <= ABSOLUTE,
                  decisive=flips["X"] <= flips["E"], mean=not failures["mean"],
                  p99=not failures["p99"])
    return dict(kl_pass=all(checks.values()), gates=checks, K_X=kx, K_E=ke, excess=delta,
                excess_ub95=excess_ub, absolute_ub95=absolute_ub, decisive_flips=flips,
                decisive_rows=sum(p["decisive_rows"] for p in prompts.values()),
                failed_prompts=failures, draws=DRAWS, bootstrap_seed=BOOT_SEED)


def judge(args):
    m, key = manifest(args.corpus)
    sealed = m["split"] == "sealed"
    complete = bool(args.upstream and args.fork)
    require(not sealed or complete, "sealed evaluation requires both bf16 controls")
    roots = {"E": args.exact, "X": args.candidate}
    for arm, root in roots.items():
        require(unseal(root / "run.json") == dict(arm=arm, manifest_sha256=key,
                binary_sha256=m["binaries"]["replay"]), f"wrong {arm} replay identity")
    prompts = {}
    for name, case in sorted(m["prompts"].items()):
        inputs = case, key, m["prefill"], m["vocab"]
        ids, truth, meta = read_shard(args.truth / name, *inputs)
        params = ids, case["rows"], m["vocab"]
        arrays, hashes, dispatches = {}, {"T": meta["sha256"]}, {}
        for arm, root in roots.items():
            arrays[arm], sidecar = metal(root / name, *params, arm)
            hashes[arm] = sidecar["sha256"]
            dispatches[arm] = sidecar["dispatches"]
        if args.upstream:
            _, arrays["upstream"], control = read_shard(args.upstream / name, *inputs, ids)
            hashes["upstream"] = control["sha256"]
        if args.fork:
            arrays["fork"], control = read_logits(args.fork / name / "fork-tf-logits.f32",
                                                  *params, "bf16", {"source": "llama.cpp"})
            hashes["fork"] = control["sha256"]
        result = measure(truth, arrays, m["calibration"])
        prompts[name] = dict(result, stratum=case["stratum"], ids_sha256=meta["ids_sha256"],
                             sha256=hashes, dispatches=dispatches)
    report = gates(prompts)
    controls = {a: float(np.mean([p[a]["mean"] for p in prompts.values()]))
                for a in arrays if a not in ARMS}
    report.update(manifest_sha256=key, split=m["split"], calibration=m["calibration"],
                  controls_complete=complete, control_kl=controls)
    seal(args.report, dict(report, prompts=prompts))
    print(encoded(report).decode())
    return not sealed or report["kl_pass"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus", "truth", "exact", "candidate", "report"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--fork", type=Path)
    sys.exit(0 if judge(parser.parse_args()) else 1)
