"""PATH fixture. Launch only the fixture target, without Instruments or hardware."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

args = sys.argv[1:]
out = Path(args[args.index("--output") + 1])
if args[0] == "record":
    assert Path("started").exists() and os.environ["GPU_LOCK_HELD"] == "fake"
    Path("recorded").touch()
    assert args[args.index("--time-limit") + 1] == ("1000ms" if Path("hang").exists() else "3540s")
    if Path("bad-record").exists():
        sys.exit(1)
    template = args[args.index("--template") + 1]
    if os.getenv("FAKE_SHADER"):
        assert template.endswith(".tracetemplate") and Path(template).is_file()
    else:
        assert template == "Metal System Trace"
    flags = dict(args[i+1].split("=", 1) for i, key in enumerate(args) if key == "--env")
    assert flags["GPU_LOCK_HELD"] == "fake" and flags["SARAGOSSA_RUST_DECODE_PROFILE"] == "1"
    assert flags.get("SARAGOSSA_TRACE_GPU_SECTIONS", "") == os.environ["FAKE_MODE"]
    chrome = Path(flags["SARAGOSSA_TRACE_CHROME"])
    assert chrome.is_absolute() and out.is_absolute()
    root = Path.cwd()
    assert args[args.index("--launch") + 1] == "--"
    launch = args[args.index("--launch")+2:]
    assert launch[:5] == [sys.executable, "-I", "-B", str(root / "tools/metal_trace_record.py"), "--target"]
    ticket = Path(launch[5])
    assert ticket.read_text() == "ready"
    assert launch[6:] == [
        str(root), str(root / "saragossa"), "qwen4-greedy", str(root / "model"),
        "--backend", "metal", "--timings", "--input-ids", "@" + str(root / "p4.ids"),
        "--max-tokens", "2", "--mtp-depth", "0"]
    env = dict(flags, PATH=os.environ["PATH"])
    if Path("detach").exists():
        # A separate parent reaps the target even when the watchdog kills
        # the entire recording session. No pipe keeps the recorder alive.
        reaper = "import subprocess,sys; subprocess.call(sys.argv[1:], start_new_session=True)"
        subprocess.Popen([sys.executable, "-c", reaper, *launch], env=env, start_new_session=True,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(500):
            if Path("target-pid").exists():
                break
            time.sleep(0.01)
        assert ticket.read_text() == Path("target-pid").read_text()
        if Path("hang").exists():
            time.sleep(15)
        if Path("failure").exists():
            sys.exit(17)
    elif not Path("unregistered").exists():
        subprocess.run(launch, env=env, check=True)
        assert ticket.read_text().isdecimal()
    out.mkdir()
    events = [dict(ph="X", pid=2, tid=3, name="prefill chunk", ts=0, dur=7000)]
    for ts in [10000, 30000]:
        if ts == 30000 and Path("short").exists():
            break
        step = dict(ph="X", pid=2, tid=4, name="AR step", ts=ts, dur=10000)
        events.append(step)
        if not os.environ["FAKE_MODE"] or Path("no-counters").exists():
            continue
        split = os.environ["FAKE_MODE"] == "dispatch"
        mode = "dispatch" if split else "stage_boundary"
        info = dict(sampling_mode=mode, section_index=0, layer=0, launches=1)
        events.append(dict(step, name="HC", cat="GPU section", args=info, dur=1000))
        if split:
            events.append(dict(step, name="mix", cat="GPU dispatch", dur=1000,
                               args=dict(info, section="HC", dispatch_index=0)))
        events.append(dict(ph="i", name="GPU section totals", cat="AR step", ts=ts, pid=2, tid=4,
                           args=dict(sampling_mode=mode, sections=1, truncated=False, expected=1,
                                     emitted=1, invalid=0, clipped=0, totals={"HC":dict(ms=1, launches=1)})))
    chrome.write_text(json.dumps({"traceEvents":events}))
    sys.exit(0)

assert args[0] == "export" and "GPU_LOCK_HELD" not in os.environ
assert Path("closed").exists() and Path("released").exists()
if Path("bad-export").exists():
    sys.exit(1)
encoders, shaders = "metal-gpu-intervals", "metal-shader-profiler-intervals"
if "--toc" in args:
    out.write_text(f"""<trace-toc><run><info><target>
        <process type="launched" pid="123" name="Python" return-exit-status="0"
        arguments="-I -B metal_trace_record.py --target ticket cwd /bin/saragossa qwen4-greedy /model --max-tokens 2 --mtp-depth 0"/></target></info>
        <data><table schema="{encoders}"/><table schema="{shaders}"/></data></run></trace-toc>""")
else:
    schema, field = (shaders, "name") if shaders in args[-1] else (encoders, "cmdbuffer-id")
    cols = "".join(f"<col><mnemonic>{key}</mnemonic></col>" for key in
                   ("start", "duration", field, "channel-name", "process"))
    rows = "".join(f'<row><start>{t*1000000}</start><duration>1000000</duration>'
                   f'<str>{i if schema == encoders else "mix"}</str><channel>Compute</channel>'
                   '<process fmt="Python (123)"/></row>' for i, t in enumerate([1, 11, 31], 41))
    out.write_text(f'<trace-query-result><node><schema name="{schema}">{cols}</schema>{rows}</node></trace-query-result>')
