"""Run and judge a sealed v4 corpus in four resumable length tiers.

    sequential_v4.py CORPUS REPLAY_BINARY OUT --lib CPU_BUILD/bin

Exit 1 on binding futility or final failure, 2 on interim efficacy (resume
with --complete-gates for full qualification), 0 only on final KL success.
"""

import argparse
from contextlib import redirect_stdout
import io
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import judge_v4 as judge
from common import ARMS, digest, encoded, manifest, require, seal, sha, unseal
from export_v4 import read_logits, read_shard
from fork_export_v4 import FORK_FILE
from group_sequential import TIERS, analyse, batches
from power_v4 import design


def plan(m):
    require(m["split"] == "sealed", "sequential runs require a sealed corpus")
    power = m["power"]
    expected = design(*(power[k] for k in (
        "paired_sd", "delta", "absolute_sd", "absolute", "discordance", "loss")))
    require(all(encoded(power.get(k)) == encoded(v) for k, v in expected.items())
            and len(m["prompts"]) == power["prompts"] and len(m["tasks"]) == power["tasks"],
            "wrong sequential design")
    return expected["sequential"]["looks"]


def run_tier(args, names):
    root, corpus = args.out, args.corpus
    cases = [word for name in names for word in ("--case", name)]

    def invoke(script, *argv):
        subprocess.run([sys.executable, "-I", "-B", Path(__file__).with_name(script),
                        corpus, *argv, *cases], check=True)

    invoke("export_v4.py", root / "T")
    invoke("export_v4.py", root / "upstream", "--truth", root / "T")
    invoke("fork_export_v4.py", root / "T", root / "fork", "--lib", args.lib)
    for arm in ARMS:
        invoke("replay_v4.py", root / "T", args.binary, arm, root / arm)


def primary_means(truth, arms):
    """Same blocked f64 KL as judge.measure, without computing secondary gates."""
    values = {a: [] for a in arms}
    for start in range(0, len(truth), 8):
        sl = slice(start, start + 8)
        lt = judge.logp(truth[sl])
        prob = np.exp(lt)
        for arm, logits in arms.items():
            kl = (prob * (lt - judge.logp(logits[sl]))).sum(axis=1)
            require(np.isfinite(kl).all() and (kl >= -1e-10).all(), "invalid KL")
            values[arm].append(np.maximum(0, kl))
    return {a: dict(mean=float(np.concatenate(parts).mean())) for a, parts in values.items()}


def interim(root, m, key, names):
    for arm in ARMS:
        require(unseal(root / arm / "run.json") == dict(arm=arm, manifest_sha256=key,
                binary_sha256=m["binaries"]["replay"]), f"wrong {arm} replay identity")
    fork = unseal(root / "fork/run.json")
    require(fork["manifest_sha256"] == key and fork["source"] == "llama.cpp", "wrong fork")
    prompts = {}
    for name in names:
        case = m["prompts"][name]
        inputs = case, key, m["prefill"], m["vocab"]
        ids, truth, meta = read_shard(root / "T" / name, *inputs)
        params = ids, case["rows"], m["vocab"]
        _, _, upstream = read_shard(root / "upstream" / name, *inputs, ids)
        _, control = read_logits(root / "fork" / name / FORK_FILE, *params, "bf16",
                                 dict(fork, truth_sha256=meta["sha256"]))
        hashes = dict(T=meta["sha256"], upstream=upstream["sha256"], fork=control["sha256"])
        arms = {}
        for arm in ARMS:
            arms[arm], sidecar = judge.metal(root / arm / name, *params, arm)
            hashes[arm] = sidecar["sha256"]
        prompts[name] = dict(primary_means(truth, arms), sha256=hashes)
    return prompts


def full_report(args):
    """Run the unchanged calibrated judge once, on *all* prompts and both controls."""
    root = args.out
    with tempfile.TemporaryDirectory(dir=root) as tmp, redirect_stdout(io.StringIO()):
        path = Path(tmp) / "kl.json"
        judge.judge(SimpleNamespace(corpus=args.corpus, truth=root / "T", exact=root / "E",
                                    candidate=root / "X", upstream=root / "upstream",
                                    fork=root / "fork", report=path))
        return unseal(path)


def observe(m, look, names, prompts):
    require(len(names) == look["prompts"] and prompts.keys() == set(names),
            "incomplete cumulative look")
    # Each complete tier adds exactly the same number of prompts to all eight
    # strata. The pooled prompt mean is therefore the registered estimator.
    delta = np.mean([prompts[k]["X"]["mean"] - prompts[k]["E"]["mean"] for k in names])
    return analyse(look, float(delta), m["power"]["paired_sd"])


def check_prefix(previous, prompts):
    for name, old in previous.items():
        new = prompts[name]
        require(old["sha256"] == new["sha256"] and
                all(old[a]["mean"] == new[a]["mean"] for a in ARMS), "changed earlier look")


def report_path(root, look):
    return root / f"look-{look['index']}.json"


def verify_report(report, m, key, look, names, previous, prior_sha):
    require(report["manifest_sha256"] == key and report["split"] == "sealed"
            and report["controls_complete"] is True and report["previous_sha256"] == prior_sha,
            "wrong sequential report identity")
    prompts = report["prompts"]
    check_prefix(previous, prompts)
    observed = observe(m, look, names, prompts)
    require(encoded(observed) == encoded(report["look"]), "inconsistent sequential decision")
    if look["index"] < len(TIERS):
        require("kl_pass" not in report and "gates" not in report, "premature KL verdict")
    else:
        require(report["calibration"] == m["calibration"], "wrong final calibration")
        checks = judge.gates(prompts)["gates"]
        checks["primary"] &= observed["decision"] == "confirmed"
        require(report["gates"] == checks and report["kl_pass"] == all(checks.values()),
                "wrong final gates")
    return observed["decision"]


def require_final(path, m, key):
    """Reject standalone, skipped, altered or post-futility reports downstream."""
    names, previous, prior_sha = [], {}, None
    looks = plan(m)
    require(report_path(path.parent, looks[-1]) == path, "expected final sequential report")
    for look, batch in zip(looks, batches(m["prompts"]), strict=True):
        names.extend(batch)
        current = report_path(path.parent, look)
        report = unseal(current)
        decision = verify_report(report, m, key, look, names, previous, prior_sha)
        require(decision != "futility", "binding futility stop")
        previous, prior_sha = report["prompts"], digest(encoded(report))
    require(report["kl_pass"], "KL gates incomplete or failed")


def run(args):
    m, key = manifest(args.corpus)
    looks = plan(m)
    require(sha(args.binary) == m["binaries"]["replay"], "unregistered replay binary")
    args.out.mkdir(parents=True, exist_ok=True)
    names, previous, prior_sha = [], {}, None
    for look, batch in zip(looks, batches(m["prompts"]), strict=True):
        names.extend(batch)
        path = report_path(args.out, look)
        cached = path.exists()
        if cached:
            report = unseal(path)
        else:
            run_tier(args, batch)
            if look["index"] == len(TIERS):
                report = full_report(args)
            else:
                prompts = dict(previous, **interim(args.out, m, key, batch))
                report = dict(split="sealed", manifest_sha256=key, controls_complete=True,
                              prompts=prompts)
            report["previous_sha256"] = prior_sha
            report["look"] = observe(m, look, names, report["prompts"])
            if "gates" in report:
                report["gates"]["primary"] &= report["look"]["decision"] == "confirmed"
                report["kl_pass"] = all(report["gates"].values())
        decision = verify_report(report, m, key, look, names, previous, prior_sha)
        if not cached:
            seal(path, report)
        print(encoded({k: v for k, v in report.items() if k != "prompts"}).decode(), flush=True)
        if decision == "futility":
            return 1
        if decision == "efficacy" and not args.complete_gates:
            return 2
        previous, prior_sha = report["prompts"], digest(encoded(report))
    return 0 if report["kl_pass"] else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("corpus", "binary", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--lib", type=Path, required=True, help="CPU-only llama.cpp shared libraries")
    parser.add_argument("--complete-gates", action="store_true",
                        help="continue past interim efficacy for full-mix confirmation and other gates")
    sys.exit(run(parser.parse_args()))
