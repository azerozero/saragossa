"""Shared file contracts and preregistered parameters for Olala v4."""

import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np

MODEL = Path.home() / "workspace/olala-ref/hfmodel"
REVISION = "94836be2ae9bfd5c7c7e7f68f481c9f14f2ee6ea"
PINS = {
    "model.safetensors": "99a208e1b45a4677ac1ce2eeaeb45150aa3c28aac173df3d22dc7985e9356442",
    "modeling_olala.py": "357c01b34490ee8650a42a8acdd38bc186bd35863edbbeb4e2bf0746e9b31bcf",
    "configuration_olala.py": "0fd6af3cbd2d08031919da5bea529743ba0aca814ec7a71514cb2870b4edeaeb",
    "config.json": "f2668c0a369eeb2285e21edb46dd6307c32d55aaaefa985a1abf0eeb73dbd8e3",
    "generation_config.json": "9265b2ab2c8c79e383e39e2b56edd4397ea31d961d1eb8a62a98a22ef66a23b5",
    "tokenizer.json": "286ead4e29f85215a29ffc035c2529c635ed2dc390d101c8738ab7bcf8f984b5",
    "tokenizer_config.json": "4841aba83ecbe01118de82ea152c8e40d5f78b5a66be81ad06a74ffd217a50de",
    "chat_template.jinja": "6c51ff5a4b38aac80d1bad398a4b02854d5577ccf46b1417d8f9b7f85b481023",
}
VERSIONS = {"torch": "2.15.0", "transformers": "5.8.0", "safetensors": "0.8.0", "numpy": "2.5.5"}
VOCAB = 151936
DOMAINS = ("prose", "code", "chat", "tools")
STRATA = tuple(f"{d}-{s}" for d in DOMAINS for s in ("independent", "greedy"))
# Independent development documents shared with the two calibration subsets.
LONG = {
    "floors": {"prose": 31745, "code": 8192, "chat": 4096, "tools": 4096},
    "margin": {"code": 31745, "prose": 4096, "tools": 8192, "chat": 4096},
}
ARMS = {
    "E": "weights,reorg",
    "X": "weights,reorg,linear,attention,geodesic,router,experts,scan,grouped_experts,attention_tiled",
}


def _without(*removed):
    return ",".join(name for name in ARMS["X"].split(",") if name not in removed)


# Only E and X are preregistered. Keep the original fast ablations on
# pilots, even though enabled Olala GEMMs now default to precise.
DEV_ARMS = {
    "X1": _without("linear"),
    "X2": _without("linear", "grouped_experts"),
    "X3": _without("linear", "grouped_experts", "scan"),
    "Xa": _without("attention_tiled"),
    "Xd": _without("geodesic", "router", "experts"),
    "Xp": ARMS["X"],
    "X1p": _without("linear"),           # X2 + precise grouped experts
    "X2p": _without("grouped_experts"),  # X2 + precise linear
}
PRECISE_ARMS = {"X", "Xp", "X1p", "X2p"}
GEMM_LEVERS = ("linear", "grouped_experts")
CHUNK = 256
PLAIN_LIMIT = 4096
QUERY_BLOCK = 512  # Independent of Metal. At 32k keys each f32 score tensor is 3 GiB.
CONTEXT = 32768
TORCH_THREADS = 4
PRE_TAIL_PROTOCOL = "c263dde8f37139b7cc1ac6819e33baf1e577d1173bdd2ca70ac6197d5fbec1cd"
HYBRID_PROTOCOL = "2d3bf6d4975608fa0da5a8613bb17bb9cdb3b369274a89b8d8e46e7c9696b630"
DRAWS = 10_000
BOOT_SEED = 20261213
EXCESS = math.log(1.001)
ABSOLUTE = 0.005
LOSS = 0.01


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checked(path):
    require(path.is_file() and not path.is_symlink() and not path.parent.is_symlink(),
            f"missing or linked artifact: {path}")
    return path


def verify_model(model):
    # The checkpoint itself may be a symlink. Verify its actual bytes, never a saved hash.
    for name, expected in PINS.items():
        require(sha(model / name) == expected, f"wrong {name} for {REVISION}")


def encoded(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode()


def parse(data):
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), "duplicate JSON key")
        return obj

    def reject(s):
        raise ValueError(f"non-finite JSON number: {s}")

    return json.loads(data, object_pairs_hook=unique, parse_constant=reject)


def write_new(path, data):
    """Publish complete files atomically, never replace a previous result."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            f.close()
            os.link(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def seal(path, obj):
    data = encoded(obj)
    write_new(path, data)
    write_new(Path(str(path) + ".sha256"), digest(data).encode())
    return digest(data)


def unseal(path):
    data = checked(path).read_bytes()
    require(digest(data) == checked(Path(str(path) + ".sha256")).read_text(),
            f"changed artifact: {path}")
    return parse(data)


def ids_bytes(ids):
    return ",".join(map(str, ids)).encode("ascii")


def validate_ids(ids, count, vocab):
    require(len(ids) == count and all(type(i) is int and 0 <= i < vocab for i in ids),
            "invalid token count or id")


def layout(n):
    """Lengths are prompt lengths. The last scored prefix reaches exactly 32k."""
    short = [(256 * (1 + (i // 3) % 4) + i % 3 - 1, 128) for i in range(n)]
    if n < 32:
        return short
    return short[:-8] + [(2048, 128)] * 4 + [(4096, 128)] * 2 + [(8192, 128), (31745, 1024)]


def torch_prefill():
    return dict(mode="full", plain_through=PLAIN_LIMIT, query_block=QUERY_BLOCK, decode=1)


def protocol():
    """Pin the actual scripts and resolved E/X variants for both splits."""
    folder = Path(__file__).parent
    scripts = {p.name: sha(p) for p in folder.glob("*.py") if not p.name.startswith("test_")}
    return dict(draws=DRAWS, bootstrap_seed=BOOT_SEED, strata=list(STRATA),
                weighting="equal strata, equal prompts within stratum",
                excess=EXCESS, absolute=ABSOLUTE, loss=LOSS, guard_factor=2,
                chunk=CHUNK, torch_prefill=torch_prefill(), quant=0, state_mode="upstream", scripts=scripts,
                resolved={arm: resolved_levers(arm, "sealed") for arm in ARMS})


def matching_protocol(m):
    current, frozen = protocol(), m["protocol"]
    if encoded(frozen) == encoded(current):
        return True
    # Keep the digest in T, E, X and power only for pinned pilots that
    # never entered either of the retired tail paths.
    previous = digest(encoded(frozen))
    if (m["split"] != "pilot" or previous not in (PRE_TAIL_PROTOCOL, HYBRID_PROTOCOL) or
            any(len(p["prompt"]) > m["prefill"] for p in m["prompts"].values())):
        return False
    del current["torch_prefill"]
    if previous == PRE_TAIL_PROTOCOL:
        del current["scripts"]["probe_tail.py"]
    else:
        current["tail_chunk"] = 256
        current["scripts"]["probe_tail.py"] = frozen["scripts"]["probe_tail.py"]
    for name in ("common.py", "export_v4.py", "calibrate_v4.py", "build_v4.py"):
        current["scripts"][name] = frozen["scripts"][name]
    return encoded(current) == encoded(frozen)


def is_digest(value):
    return isinstance(value, str) and len(value) == 64 and set(value) <= set("0123456789abcdef")


def long_layout():
    return {f"long-{subset}-{domain}": (f"{domain}-independent", p, 1024 if p == 31745 else 128)
            for subset, lengths in LONG.items() for domain, p in lengths.items()}


def manifest(root):
    m = unseal(root / "manifest.json")
    validate_manifest(m)
    return m, digest(encoded(m))


def validate_manifest(m):
    require(m["format"] == "olala-v4" and m["revision"] == REVISION and
            m["vocab"] == VOCAB and m["arms"] == ARMS and m["pins"] == PINS and
            matching_protocol(m), "wrong v4 model, lever set or protocol")
    binaries = m.get("binaries")
    require(isinstance(binaries, dict) and binaries.keys() == {"replay", "serve"} and
            all(map(is_digest, binaries.values())), "invalid replay or server identity")
    require(type(m["prefill"]) is int and m["prefill"] == PLAIN_LIMIT, "invalid plain eager limit")
    require(m["split"] in ("pilot", "sealed", "long-dev"), "unknown split")
    if m["split"] == "long-dev":
        require(m["tasks"] == {} and m["power"] is None and
                all(map(is_digest, (m["pilot_sha256"], m["calibration_manifest_sha256"],
                                    m["calibration"]["sha256"]))), "invalid long development plan")
        expected = long_layout()
    else:
        n = m["per_stratum"]
        require(type(n) is int and n >= 2, "invalid prompt count")
        expected = {f"{s}-{i:04d}": (s, p, r) for s in STRATA for i, (p, r) in enumerate(layout(n))}
    if m["split"] == "sealed":
        require(n >= 32 and n * 8 >= m["power"]["prompts"] and
                len(m["tasks"]) >= m["power"]["tasks"] and
                m["power"]["pilot_sha256"] in m["excluded"], "underpowered or unpaired hold-out")
    for key in ("mean_floor", "p99_floor", "margin"):
        x = m["calibration"][key]
        require(type(x) in (float, int) and math.isfinite(x) and x >= 0 and
                (m["split"] == "pilot" or x > 0), f"invalid {key}")
    require(m["prompts"].keys() == expected.keys(), "incomplete strata")
    seen, sources = set(), set()
    for name, (stratum, p, r) in expected.items():
        case = m["prompts"][name]
        require(case["stratum"] == stratum and case["rows"] == r, "wrong stratum or rows")
        if m["split"] == "long-dev":
            require(case["subset"] == name.split("-")[1] and case["fingerprints"] and
                    is_digest(case.get("truth_sha256")), "invalid long development case")
        validate_ids(case["prompt"], p, VOCAB)
        validate_ids(case["forced"], r - 1 if stratum.endswith("independent") else 0, VOCAB)
        key = tuple(case["prompt"])
        require(key not in seen, "duplicate prompt")
        seen.add(key)
        require(not sources.intersection(case["fingerprints"]), "duplicate source")
        sources.update(case["fingerprints"])


def arm_levers(arm, split):
    if arm in ARMS:
        return ARMS[arm]
    require(arm in DEV_ARMS, f"unknown arm: {arm}")
    require(split == "pilot", f"{arm} is only allowed on a pilot manifest")
    return DEV_ARMS[arm]


def gemm_modes(arm, enabled):
    mode = "precise" if arm in PRECISE_ARMS else "fast"
    return {name: mode if name in enabled else None for name in GEMM_LEVERS}


def resolved_levers(arm, split):
    enabled = arm_levers(arm, split).split(",")
    flags = {name: name in enabled for name in ARMS["X"].split(",")}
    flags.update(gemm_modes(arm, enabled))
    flags["attention_tiled"] = "precise" if "attention_tiled" in enabled else None
    flags["reductions"] = False
    return flags


def arm_env(arm, split="sealed"):
    fast = arm_levers(arm, split)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SARAGOSSA_", "RETI_"))}
    for lever, mode in resolved_levers(arm, split).items():
        if isinstance(mode, str):
            env["SARAGOSSA_OLALA_FAST_" + lever.upper()] = mode
    return dict(env, SARAGOSSA_OLALA_FAST=fast, SARAGOSSA_OLALA_QUANT="0",
                SARAGOSSA_OLALA_EXACT="0", SARAGOSSA_OLALA_PREFILL_CHUNK=str(CHUNK))


def bootstrap(values, groups):
    """One equally weighted mean per stratum, common indices across all columns."""
    values = np.asarray(values, dtype=np.float64)
    require(values.ndim == 2 and len(values) == len(groups) > 0 and np.isfinite(values).all(),
            "invalid paired sample")
    rng = np.random.default_rng(BOOT_SEED)
    strata = sorted(set(groups))
    draws = np.zeros((DRAWS, values.shape[1]), dtype=np.float64)
    means = []
    for group in strata:
        block = values[np.asarray(groups) == group]
        means.append(block.mean(axis=0))
        for start in range(0, DRAWS, 128):
            batch = draws[start:start + 128]
            idx = rng.integers(len(block), size=(len(batch), len(block)))
            batch += block[idx].mean(axis=1) / len(strata)
    return np.mean(means, axis=0).tolist(), np.quantile(draws, 0.95, axis=0).tolist()
