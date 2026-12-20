"""Run the frozen Rust test binary on T prefixes, one process per case.

    replay_v4.py CORPUS T REPLAY_BINARY E OUTPUT_E
    replay_v4.py CORPUS T REPLAY_BINARY X OUTPUT_X
    replay_v4.py PILOT T REPLAY_BINARY X1 OUTPUT_X1

X uses precise linear and grouped GEMMs, precise tiled prefill attention
and online decode attention. Fresh and resumed cases must match the frozen
arm and its dispatch counters. Use a separate output directory per arm.
Only E and X are allowed on sealed manifests.
"""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ARMS, DEV_ARMS, MODEL, arm_env, manifest, require, seal, sha, unseal, verify_model
from export_v4 import read_shard
from judge_v4 import metal


def replay(args):
    m, key = manifest(args.corpus)
    base_env = arm_env(args.arm, m["split"])
    binary = args.binary.resolve()
    run = dict(arm=args.arm, manifest_sha256=key, binary_sha256=sha(binary))
    require(run["binary_sha256"] == m["binaries"]["replay"], "unregistered replay binary")
    verify_model(args.model)
    if not args.out.exists():
        args.out.mkdir(parents=True)
        seal(args.out / "run.json", run)
    require(unseal(args.out / "run.json") == run, "wrong replay identity")
    names = getattr(args, "case", None) or sorted(m["prompts"])
    require(len(names) == len(set(names)) and set(names) <= m["prompts"].keys(), "bad case list")
    for name in names:
        case = m["prompts"][name]
        truth = args.truth / name
        ids = read_shard(truth, case, key, m["prefill"], m["vocab"])[0]
        params = ids, case["rows"], m["vocab"], args.arm, m["split"]
        target = args.out / name
        if target.exists():
            metal(target, *params)
            continue
        with tempfile.TemporaryDirectory(dir=args.out, prefix=".partial-") as tmp:
            env = dict(base_env, SARAGOSSA_OLALA_DIR=str(args.model.resolve()),
                       SARAGOSSA_OLALA_DIAG_IDS=str((truth / "seq.ids").resolve()),
                       SARAGOSSA_OLALA_DIAG_ROWS=str(case["rows"]),
                       SARAGOSSA_OLALA_DIAG_OUT=str(Path(tmp).resolve()))
            subprocess.run([str(binary), "olala_v4_teacher_forced_logits", "--ignored",
                            "--nocapture"], env=env, check=True)
            metal(Path(tmp), *params)
            Path(tmp).rename(target)
        print(args.arm, name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus", "truth", "binary"):
        parser.add_argument(name, type=Path)
    parser.add_argument("arm", choices=(*ARMS, *DEV_ARMS))
    parser.add_argument("out", type=Path)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--case", action="append", help="replay named shards in the given order")
    replay(parser.parse_args())
