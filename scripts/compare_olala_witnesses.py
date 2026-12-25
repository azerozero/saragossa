"""Compare complete, same-device Olala witness logs from two revisions."""

import re
import sys
from pathlib import Path


def witnesses(path):
    arms = ("exact", "E", "Xp", "v4-X", "u4", "u8")
    keys = {(arm, mode) for arm in arms for mode in ("Exact", "Upstream")}
    rows = {}
    for arm, mode, words, paths in re.findall(
        r"olala-witness (\S+) (\S+) ([0-9a-f]{16}) ([0-9a-f]{16})\b",
        Path(path).read_text(),
    ):
        key = (arm, mode)
        if key in rows or key not in keys:
            raise SystemExit(f"{path}: unexpected or repeated witness {key}")
        rows[key] = (words, paths)
    if rows.keys() != keys:
        raise SystemExit(f"{path}: missing {sorted(keys - rows.keys())}")
    return rows


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: compare_olala_witnesses.py before.log after.log")
    before, after = map(witnesses, sys.argv[1:])
    for name, pair in before.items():
        if pair != after[name]:
            raise SystemExit(f"{name} (bits, paths) {pair} != {after[name]}")
    print("All 12 Olala bit and dispatch witnesses match.")
