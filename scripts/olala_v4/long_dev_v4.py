"""Prepare only the eight independent long calibration cases for E/X development.

    long_dev_v4.py CALIBRATION_DIR PILOT_CORPUS OUTPUT_CORPUS

The calibration kept scalar observations, not logits. Export T again under
the new manifest and check it against the original per-case f32 hashes.
"""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_v4 import V3_SHA, read_calibration
from calibrate_v4 import METHOD, overlaps
from common import (ARMS, PINS, PLAIN_LIMIT, REVISION, TORCH_THREADS, VERSIONS, VOCAB,
                    digest, encoded, ids_bytes, long_layout, manifest, protocol, require,
                    seal, unseal, validate_manifest)
from export_v4 import ENV


def prepare(root, pilot_root, out):
    pilot, pilot_key = manifest(pilot_root)
    require(pilot["split"] == "pilot", "expected a development pilot")
    path = root / "calibration.json"
    calibration, key = read_calibration(path, pilot)
    plan, report = unseal(root / "manifest.json"), unseal(path)
    expected = dict(format="olala-v4", split="calibration", revision=REVISION, pins=PINS,
                    vocab=VOCAB, v3_sha256=V3_SHA, method=METHOD, threads=TORCH_THREADS,
                    tf32=False, versions=VERSIONS, env=ENV)
    require(all(encoded(plan.get(k)) == encoded(v) for k, v in expected.items()) and
            digest(encoded(plan)) == key and digest(encoded(report)) == calibration["sha256"]
            and report["method"] == METHOD, "wrong development calibration")
    long = long_layout()
    names = {f"v3-{i:03d}" for i in range(113)} | long.keys()
    require(plan["prompts"].keys() == names, "incomplete calibration plan")
    samples = {name: unseal(root / "samples" / f"{name}.json") for name in sorted(names)}
    require(digest(encoded(samples)) == report["samples_sha256"], "changed calibration samples")
    previous = {tuple(p["prompt"]) for p in pilot["prompts"].values()}
    prompts = {}
    for name in sorted(long):
        case, sample = plan["prompts"][name], samples[name]
        ids = case["prompt"] + case["forced"]
        require(sample["name"] == name and sample["manifest_sha256"] == key and
                sample["subset"] == case["subset"] and sample["ids_sha256"] == digest(ids_bytes(ids)),
                f"wrong calibration sample: {name}")
        prefix = tuple(case["prompt"])
        require(not overlaps(prefix, previous), f"reused development prefix: {name}")
        previous.add(prefix)
        prompts[name] = dict(case, truth_sha256=sample["truth_sha256"])
    m = dict(format="olala-v4", split="long-dev", revision=REVISION, pins=PINS, vocab=VOCAB,
             v3_sha256=V3_SHA, sources_sha256=plan["sources_sha256"], arms=ARMS,
             protocol=protocol(), binaries=pilot["binaries"], prefill=PLAIN_LIMIT,
             calibration=calibration, calibration_manifest_sha256=key, pilot_sha256=pilot_key,
             prompts=prompts, tasks={}, power=None)
    validate_manifest(m)
    out.mkdir(parents=True, exist_ok=False)
    print("long-dev", len(prompts), "prompts, sha256", seal(out / "manifest.json", m))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("calibration", "pilot", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    prepare(args.calibration, args.pilot, args.out)
