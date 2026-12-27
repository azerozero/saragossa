"""Fake libtest child for campaign.rs. No Metal or model files."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

env = os.environ
assert env["GPU_LOCK_HELD"] == "fake"
assert "CARGO_BUILD_JOBS" not in env
assert "RETI_QWEN4_PREFILL_PROFILE" not in env
assert "--ignored" in sys.argv and "--nocapture" in sys.argv and "--test-threads=1" in sys.argv
test = sys.argv[sys.argv.index("--exact") + 1]
print("test", test, "...", end=" ", flush=True)
if Path("admit").exists():
    print("\n" + env["XTASK_GATE_PREFIX"] + "XTASK_GATE_WAIT", flush=True)
    time.sleep(1.25)
    print(env["XTASK_GATE_PREFIX"] + "XTASK_GATE_DONE", flush=True)
if Path("hang").exists():
    print("unfinished output", end="", flush=True)
    print("probe diagnostic", file=sys.stderr, flush=True)
    Path("probe-pid").write_text(str(os.getpid()))
    time.sleep(120)
if test.endswith("::profile_qwen4_row_prefill"):
    print("prefill_dispatch fast=true seg_calls=40 onepass_rows=1 dn_scan=true dn_prework=false")
    print("prefill_partition requested=2 actual=2 steps=2 tail=0 invalid_pairs=3 valid_pairs=" +
          ("0" if Path("invalid").exists() else "1"))
    print("prefill 4 tokens, rows 2: 1.0 s wall, GPU unavailable (invalid_pairs=3)")
    print("Flash-Next profile: 3 invalid timestamp pairs skipped", file=sys.stderr)
if test == "profile":
    print("mode=" + env["SARAGOSSA_FLASH_NEXT_PROFILE"], "1.0 ms/token")
if "XTASK_PLAN" in env:
    plan = json.loads(env["XTASK_PLAN"])
    order = "BAAB" if plan["reverse"] else "ABBA"
    single = plan["single"]
    with open("slots", "a") as calls:
        print(plan["block"], single, file=calls)
    if Path("busy-once").exists() and single == 2:
        Path("busy-once").unlink()
        peak = dict(pid=42, ppid=1, comm="editor", cpu=90)
        print("XTASK_SENSOR", json.dumps(dict(phase="end", peak_competitor_cpu=90,
                                              peak_competitor=peak)))
        reason = "competitor exceeded 50% CPU (pid=42 ppid=1 comm=editor cpu=90%)"
        print("XTASK_VETO", json.dumps(dict(phase="end", reason=reason,
                                            slot=dict(block=1, slot=2, arm="A", warm=False))))
        sys.exit(101)
    ids = list(map(int, Path(env["SARAGOSSA_QWEN4_DIAG_IDS"]).read_text().split(",")))
    slots = [(0, "A", True), (1, "B", True)] if single is None else []
    for i, arm in enumerate(order):
        if single is not None:
            if single != i:
                continue
            if test.endswith("::qwen4_decode_ar_abba"):
                assert Path(sys.argv[0]).name == ("baseline" if arm == "A" else "probe")
                assert "XTASK_ENCODE_AHEAD_ARMS" not in env
                assert "SARAGOSSA_TRACE_CHROME" not in env
                assert "SARAGOSSA_TRACE_GPU_SECTIONS" not in env
                assert env["SARAGOSSA_RUST_DECODE_PROFILE_SITES"] == "0"
            else:
                assert env["SARAGOSSA_QWEN4_PREFILL_MOE_SEG"] == str(int(arm == "B"))
            slots.append((i, arm, True))
        slots.append((i, arm, False))
    decode = {"moe_decode_ar_abba": "decode-ar-moe",
              "moe_decode_mtp1_abba": "decode-mtp1-moe"}.get(test.split("::")[-1])
    takes = []
    for i, arm, warm in slots:
        pos = dict(block=plan["block"], slot=i, arm=arm, warm=warm)
        if Path("no-sensor").exists():
            print("XTASK_VETO", json.dumps(dict(phase="start", reason="sensor_error", slot=pos)))
            sys.exit(101)
        cooldown = Path(f"cooldown-{'warm' if warm else 'measured'}-{i}")
        if cooldown.exists():
            cooldown.unlink()
            print('XTASK_GATE_FAULT {"phase":"start","gpu_temp_c":51}')
            print("XTASK_VETO", json.dumps(dict(phase="start", reason="cooldown timeout", slot=pos)))
            sys.exit(101)
        takes.append(dict(position=pos, start_unix_ms=1, ttft_ns=999 if warm else (200 if arm == "A" else 100),
                          first=7 if arm == "A" or not Path("mismatch").exists() else 9,
                          rows=2, reused=0, dispatch={}))
        if decode and not Path("wrong-clock").exists():
            takes[-1]["decode_ns"] = takes[-1].pop("ttft_ns")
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
                endpoint=decode or ("ar" if single is not None else "ar-moe"), takes=takes)
    if test.endswith("::qwen4_decode_ar_abba"):
        if single is None:
            settings = json.loads(env["XTASK_ENCODE_AHEAD_ARMS"])
            assert settings == [False, True]
        else:
            assert env["SARAGOSSA_QWEN4_ENCODE_AHEAD"] == "1"
            settings = [True, True]
        assert env["SARAGOSSA_QWEN4_DECODE_TRACE"] == "0"
        line["endpoint"] = test
        for take in takes:
            # The first token stays 7, even across a divergent resume.
            stream = b"7,9" if Path("changed-tail").exists() else b"7,8"
            take["dispatch"] = dict(ids_sha256=hashlib.sha256(stream).hexdigest(),
                                    encode_ahead=settings[take["position"]["arm"] == "B"],
                                    decode_tokens=128, decode_ns=take["ttft_ns"])
    if not Path("missing").exists():
        for _ in range(2 if Path("duplicate").exists() else 1):
            print("SARAGOSSA_ABBA_V1", json.dumps(line))
if Path("skip").exists():
    print("skip: no device", file=sys.stderr)
count = int(not Path("zero").exists())
print(f"\ntest result: ok. {count} passed; 0 failed; 0 ignored; 0 measured; 1 filtered out")
if test == "bad" or Path("exit").exists():
    sys.exit(101)
