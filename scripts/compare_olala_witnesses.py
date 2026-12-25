"""Compare complete, same-device Olala witness logs from two revisions."""

import argparse
import re
from pathlib import Path


def witnesses(path, quant=None):
    if quant:
        tag = "olala-quant"
        keys = {(quant, arm) for arm in ("exact", "packed")}
    else:
        tag = "olala-witness"
        arms = ("exact", "E", "Xp", "v4-X", "u4", "u8")
        keys = {(arm, mode) for arm in arms for mode in ("Exact", "Upstream")}
    rows = {}
    for line in Path(path).read_text().splitlines():
        if tag + " " not in line:
            continue
        row = line.split(tag + " ", 1)[1]
        match = re.fullmatch(r"(\S+) (\S+) ([0-9a-f]{16}) ([0-9a-f]{16})", row)
        if not match:
            raise SystemExit(f"{path}: malformed {tag} row")
        arm, mode, words, paths = match.groups()
        key = (arm, mode)
        if key in rows or key not in keys:
            raise SystemExit(f"{path}: unexpected or repeated witness {key}")
        rows[key] = (words, paths)
    if rows.keys() != keys:
        raise SystemExit(f"{path}: missing {sorted(keys - rows.keys())}")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quant", choices=("u4", "u8"))
    parser.add_argument("logs", nargs=2)
    args = parser.parse_args()
    before, after = (witnesses(path, args.quant) for path in args.logs)
    for name, pair in before.items():
        if pair != after[name]:
            raise SystemExit(f"{name} (bits, paths) {pair} != {after[name]}")
    print(f"All {len(before)} Olala bit and dispatch witnesses match.")
