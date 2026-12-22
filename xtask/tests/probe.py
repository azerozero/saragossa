"""Fake libtest child for campaign.rs. No Metal or model files."""
import hashlib
import json
import os
from pathlib import Path
import sys

env = os.environ
assert env["GPU_LOCK_HELD"] == "fake"
assert "RETI_QWEN4_PREFILL_PROFILE" not in env
assert "--ignored" in sys.argv and "--nocapture" in sys.argv and "--test-threads=1" in sys.argv
test = sys.argv[sys.argv.index("--exact") + 1]
print("test", test, "...")
if test == "profile":
    print("mode=" + env["SARAGOSSA_FLASH_NEXT_PROFILE"], "1.0 ms/token")
if "XTASK_PLAN" in env:
    plan = json.loads(env["XTASK_PLAN"])
    ids = list(map(int, Path(env["SARAGOSSA_QWEN4_DIAG_IDS"]).read_text().split(",")))
    order = "BAAB" if plan["reverse"] else "ABBA"
    single = plan["single"]
    slots = [(0, "A", True), (1, "B", True)] if single is None else []
    for i, arm in enumerate(order):
        if single is not None:
            if single != i:
                continue
            assert env["SARAGOSSA_QWEN4_PREFILL_MOE_SEG"] == str(int(arm == "B"))
            slots.append((i, arm, True))
        slots.append((i, arm, False))
    takes = []
    for i, arm, warm in slots:
        pos = dict(block=plan["block"], slot=i, arm=arm, warm=warm)
        takes.append(dict(position=pos, start_unix_ms=1, ttft_ns=999 if warm else (200 if arm == "A" else 100),
                          first=7 if arm == "A" or not Path("mismatch").exists() else 9,
                          rows=2, reused=0, dispatch={}))
    if Path("slot").exists():
        takes.append(takes[-1])
    if Path("warm").exists():
        takes.pop(0)
    if Path("time").exists():
        takes[-1]["ttft_ns"] = 0
    if Path("reuse").exists():
        takes[-1]["reused"] = 1
    if Path("rows").exists():
        takes[-1]["rows"] = 1
    digest = hashlib.sha256(b"".join(i.to_bytes(8, "little") for i in ids)).hexdigest()
    line = dict(revision="wrong" if Path("revision").exists() else "test-revision",
                n=len(ids), prompt_sha256="wrong" if Path("prompt").exists() else digest,
                endpoint="ar" if single is not None else "ar-moe", takes=takes)
    if not Path("missing").exists():
        for _ in range(2 if Path("duplicate").exists() else 1):
            print("SARAGOSSA_ABBA_V1", json.dumps(line))
if Path("skip").exists():
    print("skip: no device", file=sys.stderr)
count = int(not Path("zero").exists())
print(f"test result: ok. {count} passed; 0 failed; 0 ignored; 0 measured; 1 filtered out")
if test == "bad" or Path("exit").exists():
    sys.exit(101)
