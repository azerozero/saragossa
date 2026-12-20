"""Freeze a deterministic pilot or a powered, disjoint hold-out before inference.

Input is offline UTF-8 JSONL, one independent document per line. Each record
has a stable "id", "domain" (prose/code/chat/tools) and "text" including the
independent continuation. Supply multilingual prose, multi-turn chats and
tool transcripts rendered in Olala format. Chat/tool excerpts start with
the first user turn to omit the shared system preamble. Use the same id for all
extracts of one document. No joining, padding or recycling short documents.

For a hold-out, --pilot supplies the excluded development manifest, --power
is the sealed power_v4 result, and --calibration is the sealed calibrate_v4
result. Pass its directory and previous development sets with --exclude.
"""

import argparse
import math
from pathlib import Path
import random
import subprocess
import sys
import unicodedata

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (ARMS, CHUNK, DOMAINS, MODEL, PINS, PLAIN_LIMIT, REVISION, STRATA, VOCAB,
                    arm_env, digest, encoded, ids_bytes, layout, manifest, parse, protocol,
                    require, resolved_levers, seal, sha, torch_prefill, unseal, validate_ids)
from downstream_v4 import make_tasks, task_key
from power_v4 import design

V3_SHA = "866b872646d6c04269967c273cd6310158a613db1fafafb94519828515323b7c"


def preflight(binary):
    """Reject an older binary even if its flag parser silently ignores new levers."""
    test = "decode_resident::olala::v4_tests::olala_v4_check_levers"
    marker = "olala_v4_config="
    for arm in ARMS:
        run = subprocess.run([str(binary.resolve()), test, "--exact", "--ignored", "--nocapture"],
                             env=arm_env(arm), check=True, capture_output=True, text=True)
        configs = [parse(line.partition(marker)[2]) for line in run.stdout.splitlines()
                   if marker in line]
        require("1 passed" in run.stdout and test in run.stdout and len(configs) == 1,
                f"missing Rust lever preflight for {arm}")
        expected = dict(resolved=resolved_levers(arm, "sealed"), chunk=CHUNK, quant=0)
        require(encoded(configs[0]) == encoded(expected), f"wrong Rust configuration for {arm}")


def normalized(text):
    return digest(" ".join(unicodedata.normalize("NFKC", text).casefold().split()).encode())


def transcript(text):
    start = text.find("<|im_start|>user")
    return text[start:] if start >= 0 else text


def exclusions(v3, previous, tokenizer):
    require(sha(v3) == V3_SHA, "expected the pinned v3 greedy.json")
    cases = parse(v3.read_bytes())["cases"]
    require(len(cases) == 113, "incomplete v3 exclusion list")
    ids = {tuple(c["ids"]) for c in cases}
    used, tasks = set(), set()
    for case in cases:
        text = transcript(case["rendered"])
        if text:
            used.add(normalized(text))
            ids.add(tuple(tokenizer.encode(text, add_special_tokens=False).ids))
    for m in previous:
        for case in m["prompts"].values():
            used.update(case["fingerprints"])
            ids.add(tuple(case["prompt"]))
        tasks.update(task_key(t["request"]) for t in m["tasks"].values())
    return ids, used, tasks


def records(path, tokenizer):
    pools = {d: [] for d in DOMAINS}
    with path.open(encoding="utf-8") as f:
        for line in f:
            rec = parse(line)
            text, doc, domain = rec["text"], rec["id"], rec["domain"]
            require(domain in pools and isinstance(doc, str) and doc.strip() and
                    isinstance(text, str) and text.strip(), "bad source document")
            if domain in ("chat", "tools"):
                text = transcript(text)
            ids = tokenizer.encode(text, add_special_tokens=False).ids
            validate_ids(ids, len(ids), VOCAB)
            fingerprints = [normalized(doc), normalized(text), digest(ids_bytes(ids))]
            pools[domain].append((ids, fingerprints))
    return pools


def select(pools, tokenizer, n, seed, excluded, used):
    rng = random.Random(seed)
    prompts = {}
    for pool in pools.values():
        rng.shuffle(pool)
    # Reserve scarce long documents first. Break length ties in seeded order.
    slots = []
    for stratum in STRATA:
        for i, (p, r) in enumerate(layout(n)):
            count = p + (r - 1 if stratum.endswith("independent") else 0)
            slots.append((count, stratum, i, p, r))
    rng.shuffle(slots)
    for count, stratum, i, p, r in sorted(slots, key=lambda x: -x[0]):
        domain = stratum.split("-")[0]
        pool = pools[domain]
        for j, (ids, fingerprints) in enumerate(pool):
            if len(ids) < count or used.intersection(fingerprints):
                continue
            prompt = tuple(ids[:p])
            if any(prompt[:len(old)] == old[:p] for old in excluded):
                continue
            text = tokenizer.decode(ids[:p], skip_special_tokens=False)
            if domain == "prose" and text.isascii():
                continue
            if domain == "chat" and (text.count("<|im_start|>user") < 2 or
                                     "<|im_start|>assistant" not in text):
                continue
            if domain == "tools" and "<|channel_start|>tools" not in text:
                continue
            marks = fingerprints + [normalized(text)]
            if used.intersection(marks):
                continue
            used.update(marks)
            excluded.add(prompt)
            pool.pop(j)
            prompts[f"{stratum}-{i:04d}"] = dict(
                stratum=stratum, rows=r, prompt=list(prompt), forced=ids[p:count],
                fingerprints=marks,
            )
            break
        else:
            raise ValueError(f"{stratum}: exhausted independent sources for {count} tokens")
    return prompts


def read_calibration(path, pilot):
    """Use the same frozen estimates for pilot rejudging and the hold-out."""
    data = unseal(path)
    plan = unseal(path.parent / "manifest.json")
    key = digest(encoded(plan))
    require(plan["split"] == "calibration" and key == data["manifest_sha256"],
            "wrong calibration manifest")
    require(encoded(plan.get("torch_prefill")) == encoded(torch_prefill()) and
            plan.get("prefill") == PLAIN_LIMIT and "tail_chunk" not in plan,
            "wrong calibration prefill")
    used = {mark for case in plan["prompts"].values() for mark in case["fingerprints"]}
    require(all(used.isdisjoint(p["fingerprints"]) for p in pilot["prompts"].values()),
            "pilot reuses calibration sources")
    fields = ("mean_floor", "p99_floor", "margin")
    for field in fields:
        require(type(data[field]) in (float, int) and math.isfinite(data[field]) and data[field] > 0,
                f"missing positive calibrated {field}")
    return dict({k: data[k] for k in fields}, sha256=digest(encoded(data))), key


def freeze(args):
    from tokenizers import Tokenizer

    sealed = args.pilot is not None
    require(sealed == bool(args.power) == bool(args.calibration),
            "--pilot, --power and --calibration must be supplied together")
    require(args.prefill == PLAIN_LIMIT and args.pilot_per_stratum >= 2, "invalid design")
    require(args.pilot_tasks >= 8 and args.pilot_tasks % 4 == 0, "use balanced pilot tasks")
    require(sha(args.model / "tokenizer.json") == PINS["tokenizer.json"], "wrong tokenizer")
    binaries = {"replay": sha(args.replay_bin), "serve": sha(args.serve_bin)}
    preflight(args.replay_bin)
    # Earlier candidates may have different code hashes. Exclusion only
    # requires their intact identities, never authorizes scoring them again.
    previous = []
    for root in args.exclude:
        path = root / "manifest.json"
        old = unseal(path)
        require(old["format"] == "olala-v4", "unknown exclusion manifest")
        previous.append((old, sha(path)))
    calibration = dict(mean_floor=0, p99_floor=0, margin=0)
    power = None
    n, tasks = args.pilot_per_stratum, args.pilot_tasks
    if sealed:
        pilot, key = manifest(args.pilot)
        previous.append((pilot, key))
        power = unseal(args.power)
        require(pilot["split"] == "pilot" and key == power["pilot_sha256"] and
                pilot["binaries"] == binaries and pilot["prefill"] == args.prefill,
                "power pilot, binaries or prefill changed")
        expected = design(*(power[k] for k in (
            "paired_sd", "delta", "absolute_sd", "absolute", "discordance", "loss")))
        require(all(power[k] == v for k, v in expected.items()), "inconsistent power calculation")
        n, tasks = power["prompts"] // len(STRATA), power["tasks"]
        calibration, cal_key = read_calibration(args.calibration, pilot)
        require(any(k == cal_key for _, k in previous), "missing --exclude for the calibration manifest")
        if "long_dev" in power:
            long = power["long_dev"]
            require(long["calibration_manifest_sha256"] == cal_key and
                    long["calibration_sha256"] == calibration["sha256"] and
                    power["paired_sd"] >= long["paired_sd"] and power["absolute_sd"] >= long["absolute_sd"],
                    "power used a different calibration or ignored long development variance")
    tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    ids, used, prior_tasks = exclusions(args.v3, [m for m, _ in previous], tokenizer)
    sources_sha = sha(args.sources)
    pools = records(args.sources, tokenizer)
    prompts = select(pools, tokenizer, n, args.seed, ids, used)
    require(sha(args.sources) == sources_sha, "source file changed during build")
    require(binaries == {"replay": sha(args.replay_bin), "serve": sha(args.serve_bin)},
            "binaries changed during build")
    obj = dict(format="olala-v4", split="sealed" if sealed else "pilot", seed=args.seed,
               revision=REVISION, pins=PINS, vocab=VOCAB, v3_sha256=V3_SHA,
               excluded=[key for _, key in previous], sources_sha256=sources_sha,
               binaries=binaries, arms=ARMS, protocol=protocol(), calibration=calibration, power=power,
               prefill=args.prefill, per_stratum=n, prompts=prompts,
               tasks=make_tasks(tasks, args.seed, prior_tasks))
    args.out.mkdir(parents=True, exist_ok=False)
    key = seal(args.out / "manifest.json", obj)
    print(obj["split"], len(prompts), "prompts,", tasks, "tasks, sha256", key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--v3", type=Path, default=MODEL.parent / "goldens/corpus-v3/greedy.json")
    parser.add_argument("--replay-bin", type=Path, required=True)
    parser.add_argument("--serve-bin", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--prefill", type=int, default=PLAIN_LIMIT, choices=[PLAIN_LIMIT],
                        help="plain eager cutoff, independent of the full prompt length")
    parser.add_argument("--pilot-per-stratum", type=int, default=3)
    parser.add_argument("--pilot-tasks", type=int, default=200)
    parser.add_argument("--pilot", type=Path)
    parser.add_argument("--power", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--exclude", type=Path, action="append", default=[])
    freeze(parser.parse_args())


if __name__ == "__main__":
    main()
