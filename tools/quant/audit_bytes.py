"""Audit of the serialized bytes of an MLX checkpoint: language and total bpw.

  python3 -I audit_bytes.py MODEL [--limit 4.2] [--params 26895998464]
  python3 -I audit_bytes.py                      # stdlib self-tests

Reads only the safetensors headers. Language = `language_model.*` tensors,
or `model.language_model.*` and `lm_head.*` in HF names (`saragossa convert`)
(codes, scales, biases and fixed tensors); the rest (vision, MTP) goes into
the total published alongside. The denominator is the language parameter count
of the BF16 model (Qwen3.8-27B by default). Refusal (exit code 1) if the language
bpw exceeds the limit or differs from `allocation.json.actual_bpw` when it exists.
"""
import argparse
import json
from pathlib import Path
import struct
import sys

QWEN38_27B_LANGUAGE_PARAMS = 26_895_998_464


def header(path):
    with open(path, "rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(size))


def is_language(key):
    """MLX names (`language_model.*`) or raw HF names from `saragossa convert`."""
    return key.startswith(("language_model.", "model.language_model.", "lm_head."))


def audit(model, params=QWEN38_27B_LANGUAGE_PARAMS, limit=None):
    language = other = 0
    files = sorted(Path(model).glob("*.safetensors"))
    if not files:
        raise ValueError(f"no safetensors in {model}")
    for path in files:
        for key, entry in header(path).items():
            if key == "__metadata__":
                continue
            start, end = entry["data_offsets"]
            if is_language(key):
                language += end - start
            else:
                other += end - start
    report = dict(model=str(model), language_bytes=language, other_bytes=other,
                  language_bpw=language * 8 / params, total_bpw=(language + other) * 8 / params,
                  params=params, files=[p.name for p in files])
    allocation = Path(model) / "allocation.json"
    if allocation.is_file():
        planned = json.loads(allocation.read_text())["actual_bpw"]
        report["allocation_bpw"] = planned
        if abs(planned - report["language_bpw"]) > 1e-6:
            report["refused"] = "mismatch with allocation.json"
    if limit is not None and report["language_bpw"] > limit:
        report["refused"] = f"above {limit} bpw"
    return report


def _self_check():
    import tempfile

    def write(path, tensors):
        head = {k: dict(dtype="U8", shape=[n], data_offsets=[0, n]) for k, n in tensors.items()}
        raw = json.dumps(head).encode()
        path.write_bytes(struct.pack("<Q", len(raw)) + raw)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write(root / "model-1.safetensors", {"language_model.a": 50, "vision_tower.b": 10, "__metadata__": 0})
        write(root / "mtp.safetensors", {"fc.weight": 5})
        assert is_language("model.language_model.layers.0.x") and is_language("lm_head.scales")
        assert not is_language("mtp.fc.weight") and not is_language("model.visual.x")
        out = audit(root, params=100, limit=4.2)
        assert out["language_bpw"] == 4.0 and out["total_bpw"] == 5.2 and "refused" not in out
        assert "refused" in audit(root, params=100, limit=3.9)
        (root / "allocation.json").write_text(json.dumps(dict(actual_bpw=4.1)))
        assert audit(root, params=100)["refused"] == "mismatch with allocation.json"


def main():
    if len(sys.argv) == 1:
        _self_check()
        print("audit_bytes: stdlib self-tests ok")
        return 0
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path)
    parser.add_argument("--limit", type=float)
    parser.add_argument("--params", type=int, default=QWEN38_27B_LANGUAGE_PARAMS)
    args = parser.parse_args()
    report = audit(args.model, args.params, args.limit)
    print(json.dumps(report, indent=1))
    return 1 if "refused" in report else 0


if __name__ == "__main__":
    sys.exit(main())
