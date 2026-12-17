"""Full-distribution Olala v4 gates, adapted from the Qwen4 held-out evaluator.

    judge_v4.py CORPUS T E X REPORT [--upstream BF16 --fork FORK]
    judge_v4.py PILOT T E X1 REPORT --candidate-arm X1 [--force]

FORK/<case>/fork-tf-logits.f32 uses the same little-endian f32 format
and .json keys as Metal, source "llama.cpp", compute_dtype "bf16".
Controls are descriptive only. Both are required for a sealed report.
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
from common import (ABSOLUTE, ARMS, BOOT_SEED, DEV_ARMS, DRAWS, EXCESS, PRECISE_ARMS,
                    arm_levers, bootstrap, encoded, gemm_modes, manifest, require, seal, unseal)
from export_v4 import read_logits, read_shard

METAL_FILE = "metal-tf-logits.f32"


def metal(folder, ids, rows, vocab, arm, split="sealed"):
    fast = arm_levers(arm, split)
    expected = dict(source="saragossa", fast=fast, quant=0, state_mode="upstream", chunk=256)
    data, meta = read_logits(folder / METAL_FILE, ids, rows, vocab, "f32", expected)
    enabled = set(fast.split(","))
    flags = {name: name in enabled for name in ARMS["X"].split(",")}
    flags["reductions"] = False
    flags["attention_tiled"] = "precise" if "attention_tiled" in enabled else None
    # Frozen replays recorded boolean GEMMs without precision counters.
    # Only the original arms can use that complete legacy schema.
    legacy = arm not in PRECISE_ARMS and encoded(meta.get("resolved")) == encoded(flags)
    if not legacy:
        flags.update(gemm_modes(arm, enabled))
        require(encoded(meta.get("resolved")) == encoded(flags), f"{folder}: lever mismatch")
    tiled = ("tiled_attention_steel", "tiled_attention_nax")
    phases = ("dispatches", "prefill_dispatches", "decode_dispatches")
    require(all(isinstance(meta.get(p), dict) for p in phases), f"{folder}: missing dispatches")
    precise = ("linear_precise", "grouped_precise")
    if legacy:
        require(not any(k in meta[p] for k in precise for p in phases),
                f"{folder}: mixed GEMM counter schemas")
    for name in ("linear_nax", "tiled_scan", "grouped_products", *tiled,
                 *(() if legacy else precise)):
        counts = [meta[phase].get(name) for phase in phases]
        total, prefill, decode = counts
        require(all(type(n) is int and n >= 0 for n in counts) and total == prefill + decode,
                f"{folder}: invalid counter {name}")
        if name in tiled:
            require(decode == 0, f"{folder}: tiled attention in decode")
    if arm in DEV_ARMS:
        for lever, counter in (("linear", "linear_nax"), ("scan", "tiled_scan"),
                               ("grouped_experts", "grouped_products")):
            require(lever in enabled or meta["dispatches"][counter] == 0,
                    f"{folder}: dispatch for disabled {lever}")
    dispatched = any(meta["dispatches"][name] for name in tiled)
    prompt_len = len(ids) - rows + 1
    require(dispatched == ("attention_tiled" in enabled and prompt_len > 1),
            f"{folder}: tiled attention dispatch mismatch")
    if not legacy:
        # Six projections and two expert products per layer, 36 layers.
        full, tail = divmod(prompt_len, expected["chunk"])
        for lever, total, counter, per_layer, minimum in (
                ("linear", "linear_nax", "linear_precise", 6, 32),
                ("grouped_experts", "grouped_products", "grouped_precise", 2, 2)):
            count = meta["dispatches"][total]
            split_count = meta["dispatches"][counter]
            require(meta["decode_dispatches"][total] == meta["decode_dispatches"][counter] == 0,
                    f"{folder}: {lever} in decode")
            require(split_count == (count if flags[lever] == "precise" else 0),
                    f"{folder}: wrong {lever} precision counter")
            if arm in PRECISE_ARMS:
                chunks = full + (tail >= minimum)
                require(count == (chunks * 36 * per_layer if lever in enabled else 0),
                        f"{folder}: incomplete {lever} dispatches")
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
        require("kl_pass" in previous and "prompts" in previous, f"not a judge report: {path}")
    # Finish validation and stage both files before replacing either one.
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

        require(not sealed, "cannot override sealed calibration")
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
        prompts[name] = dict(result, stratum=case["stratum"], ids_sha256=meta["ids_sha256"],
                             sha256=hashes, dispatches=dispatches)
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
