"""Full-distribution Olala v4 gates, adapted from the Qwen4 held-out evaluator.

    judge_v4.py CORPUS T E X REPORT [--upstream BF16 --fork FORK]
    judge_v4.py PILOT T E X1 REPORT --candidate-arm X1 [--force]

FORK/<case>/fork-tf-logits.f32 uses the same little-endian f32 format
and .json keys as Metal, source "llama.cpp", compute_dtype "bf16".
Controls are descriptive only. Both are required for a sealed report.
Long development reports estimate prompt-level variance without a gate verdict.
Pilot ablations use their actual name throughout the report, including K_X1
etc. Only X can supply the E/X observations used by power_v4.
"""

import argparse
from contextlib import contextmanager
from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (ABSOLUTE, BOOT_SEED, CHUNK, DEV_ARMS, DRAWS, EXCESS, PRECISE_ARMS,
                    arm_levers, bootstrap, encoded, gemm_modes, manifest, require, resolved_levers,
                    seal, unseal)
from export_v4 import read_logits, read_shard

METAL_FILE = "metal-tf-logits.f32"

# Pinned Olala-v1.0 mixer layout and accelerated products per layer.
MAMBA_LAYERS = 29
ATTENTION_LAYERS = 7
LAYERS = MAMBA_LAYERS + ATTENTION_LAYERS
PROJECTIONS_PER_LAYER = 6
GROUPED_PRODUCTS_PER_LAYER = 2
LINEAR_MIN_ROWS = 32


def expected_dispatches(prompt_len, flags):
    """Count the pinned model's accelerated products on the full prompt call."""
    full, tail = divmod(prompt_len, CHUNK)
    multi = full + (tail >= 2)
    # Singleton tails use decode kernels.
    linear_chunks = full + (tail >= LINEAR_MIN_ROWS)
    linear = LAYERS * PROJECTIONS_PER_LAYER * linear_chunks if flags["linear"] else 0
    grouped = LAYERS * GROUPED_PRODUCTS_PER_LAYER * multi if flags["grouped_experts"] else 0
    return dict(linear_nax=linear, linear_precise=linear if flags["linear"] == "precise" else 0,
                grouped_products=grouped,
                grouped_precise=grouped if flags["grouped_experts"] == "precise" else 0,
                tiled_scan=MAMBA_LAYERS * multi if flags["scan"] else 0,
                tiled_attention_nax=ATTENTION_LAYERS * multi if flags["attention_tiled"] else 0,
                tiled_attention_steel=0)


def metal(folder, ids, rows, vocab, arm, split="sealed"):
    fast = arm_levers(arm, split)
    expected = dict(source="saragossa", fast=fast, quant=0, state_mode="upstream", chunk=CHUNK)
    data, meta = read_logits(folder / METAL_FILE, ids, rows, vocab, "f32", expected)
    flags = resolved_levers(arm, split)
    require(encoded(meta.get("resolved")) == encoded(flags), f"{folder}: lever mismatch")
    counts = expected_dispatches(len(ids) - rows + 1, flags)
    phases = ("dispatches", "prefill_dispatches", "decode_dispatches")
    for phase in phases:
        require(isinstance(meta.get(phase), dict) and meta[phase].keys() == counts.keys(),
                f"{folder}: wrong {phase} fields")
    for name in counts:
        values = [meta[phase][name] for phase in phases]
        total, prefill, decode = values
        require(all(type(n) is int and n >= 0 for n in values) and total == prefill + decode,
                f"{folder}: invalid counter {name}")
        require(decode == 0, f"{folder}: {name} in decode")
    # Sealed prompts fit the 32768-token KV window, so the registered NAX
    # path never wraps. Pilot attention may also run on Steel.
    observed = meta["dispatches"].copy()
    if split == "pilot":
        observed["tiled_attention_nax"] += observed.pop("tiled_attention_steel")
        del counts["tiled_attention_steel"]
    for name, count in counts.items():
        actual = observed[name]
        require(actual == count, f"{folder}: expected {count} {name} dispatches, got {actual}")
    return data, meta


def logp(x):
    x = x.astype(np.float64)
    x -= x.max(axis=1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=1, keepdims=True))


def measure(truth, arms, calibration, candidate="X"):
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
        result[stat + "_pass"] = result[candidate][stat] <= limit
    result["decisive_rows"] = count
    return result


def gates(prompts, candidate="X"):
    sample, groups = [], []
    for _, p in sorted(prompts.items()):
        x, e = p[candidate]["mean"], p["E"]["mean"]
        sample.append([x - e, x, e])
        groups.append(p["stratum"])
    (delta, kx, ke), (excess_ub, absolute_ub, _) = bootstrap(sample, groups)
    flips = {a: sum(p[a]["flips"] for p in prompts.values()) for a in ("E", candidate)}
    failures = {s: [name for name, p in prompts.items() if not p[s + "_pass"]]
                for s in ("mean", "p99")}
    checks = dict(primary=excess_ub <= EXCESS, absolute=absolute_ub <= ABSOLUTE,
                  decisive=flips[candidate] <= flips["E"], mean=not failures["mean"],
                  p99=not failures["p99"])
    return dict(kl_pass=all(checks.values()), gates=checks, K_E=ke, excess=delta,
                excess_ub95=excess_ub, absolute_ub95=absolute_ub, decisive_flips=flips,
                decisive_rows=sum(p["decisive_rows"] for p in prompts.values()),
                failed_prompts=failures, draws=DRAWS, bootstrap_seed=BOOT_SEED,
                **{f"K_{candidate}": kx})


@contextmanager
def checking_replay(arm):
    try:
        yield
    except (KeyError, TypeError, ValueError, OSError) as error:
        raise ValueError(f"{error}. Rerun the {arm} replay in a fresh directory.") from error


def write_report(path, report, force):
    if not force:
        seal(path, report)
        return
    if path.exists():
        previous = unseal(path)
        require(("kl_pass" in previous or "long_dev" in previous) and "prompts" in previous,
                f"not a judge report: {path}")
    # Each rename is atomic, the pair is not. After an interruption between
    # renames unseal rejects the mismatch. Rejudge into a fresh path.
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "report"
        seal(staged, report)
        staged.replace(path)
        (staged.parent / "report.sha256").replace(Path(str(path) + ".sha256"))


def judge(args):
    m, key = manifest(args.corpus)
    candidate = getattr(args, "candidate_arm", "X")
    require(candidate != "E", "E is the baseline, not a candidate")
    fast = arm_levers(candidate, m["split"])
    sealed = m["split"] == "sealed"
    if getattr(args, "calibration", None):
        from build_v4 import read_calibration

        require(m["split"] == "pilot", "cannot override sealed or long development calibration")
        calibration, _ = read_calibration(args.calibration, m)
        m = dict(m, calibration=calibration)
    complete = bool(args.upstream and args.fork)
    require(not sealed or complete, "sealed evaluation requires both bf16 controls")
    roots = {"E": args.exact, candidate: args.candidate}
    for arm, root in roots.items():
        with checking_replay(arm):
            require(unseal(root / "run.json") == dict(arm=arm, manifest_sha256=key,
                    binary_sha256=m["binaries"]["replay"]), f"wrong {arm} replay identity")
    prompts = {}
    for name, case in sorted(m["prompts"].items()):
        inputs = case, key, m["prefill"], m["vocab"]
        ids, truth, meta = read_shard(args.truth / name, *inputs)
        params = ids, case["rows"], m["vocab"]
        arrays, hashes, dispatches = {}, {"T": meta["sha256"]}, {}
        for arm, root in roots.items():
            with checking_replay(arm):
                arrays[arm], sidecar = metal(root / name, *params, arm, m["split"])
            hashes[arm] = sidecar["sha256"]
            dispatches[arm] = sidecar["dispatches"]
        if args.upstream:
            _, arrays["upstream"], control = read_shard(args.upstream / name, *inputs, ids)
            hashes["upstream"] = control["sha256"]
        if args.fork:
            arrays["fork"], control = read_logits(args.fork / name / "fork-tf-logits.f32",
                                                  *params, "bf16", {"source": "llama.cpp"})
            hashes["fork"] = control["sha256"]
        result = measure(truth, arrays, m["calibration"], candidate)
        if m["split"] == "long-dev":
            del result["mean_pass"], result["p99_pass"]
            result.update(prompt_tokens=len(case["prompt"]), rows=case["rows"],
                          excess=result["X"]["mean"] - result["E"]["mean"])
        prompts[name] = dict(result, stratum=case["stratum"], ids_sha256=meta["ids_sha256"],
                             sha256=hashes, dispatches=dispatches)
    if m["split"] == "long-dev":
        from power_v4 import prompt_stats

        # These prompts contributed to calibration. Never issue a gate verdict on them.
        report = dict(long_dev=prompt_stats(prompts))
    else:
        report = gates(prompts, candidate)
    if candidate in DEV_ARMS:
        report.update(candidate_arm=candidate, candidate_levers=fast)
        if candidate in PRECISE_ARMS:
            report["gemm_precision"] = gemm_modes(candidate, fast.split(","))
    controls = {a: float(np.mean([p[a]["mean"] for p in prompts.values()]))
                for a in arrays if a not in roots}
    report.update(manifest_sha256=key, split=m["split"], calibration=m["calibration"],
                  controls_complete=complete, control_kl=controls)
    write_report(args.report, dict(report, prompts=prompts), getattr(args, "force", False))
    print(encoded(report).decode())
    return not sealed or report["kl_pass"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus", "truth", "exact", "candidate", "report"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--fork", type=Path)
    parser.add_argument("--calibration", type=Path, help="rejudge a pilot with frozen f32 estimates")
    parser.add_argument("--candidate-arm", choices=("X", *DEV_ARMS), default="X",
                        help="compare this arm with E (default X, ablations require a pilot)")
    parser.add_argument("--force", action="store_true", help="replace an existing judge report and digest")
    sys.exit(0 if judge(parser.parse_args()) else 1)
