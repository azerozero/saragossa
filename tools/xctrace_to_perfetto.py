"""Convert Instruments compute encoder intervals or sampled Shader Timeline data to Chrome trace JSON."""

import argparse
from collections import defaultdict
import heapq
from itertools import islice
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metal_trace_export import KERNEL_FIELDS, parse_xml, select_run, table_xpath, xml_elements
from perf_io import atomic_outputs, check_outputs, InputBudget, LimitExceeded
from xctrace_decode import decode_window

ENCODERS = "metal-gpu-intervals"
SHADERS = "metal-shader-profiler-intervals"
SCHEMAS = (ENCODERS, "metal-gpu-execution-intervals", "gpu-execution-intervals")
LABELS = (*KERNEL_FIELDS, "pipeline-name", "pipeline-state", "pipeline", "pipeline-label", "pso-label",
          "label", "event-label", "formatted-label")


def export(trace, directory, number=None, *, shader_timeline=False, encoders=None):
    """Only decode needs a second table, selected from the very same run."""
    shader_timeline = shader_timeline or encoders is not None
    command = ["xcrun", "xctrace", "export", "--input", str(trace), "--output"]
    toc = directory / "toc.xml"
    subprocess.run([*command, str(toc), "--toc"], check=True)
    run, base = select_run(parse_xml(InputBudget(4).read(toc)), number)
    schemas = {t.get("schema") for t in run.findall("./data/table")
               if t.get("schema")}
    choices = (SHADERS,) if shader_timeline else SCHEMAS
    schema = next((name for name in choices if name in schemas), None)
    if not schema:
        kind = f"Shader Timeline ({SHADERS})" if shader_timeline else "GPU execution intervals"
        raise ValueError(f"No {kind} table. Available schemas (xctrace export --toc): "
                         + (", ".join(sorted(schemas)) or "<none>"))
    table = directory / "gpu.xml"
    xpath = table_xpath(run, base, schema)
    if encoders is not None:
        encoder_xpath = table_xpath(run, base, ENCODERS)
        subprocess.run([*command, str(encoders), "--xpath", encoder_xpath], check=True)
    subprocess.run([*command, str(table), "--xpath", xpath], check=True)
    return table, schema, run


def process_pids(run, process):
    """Resolve recorded executables and the launch helper within one run."""
    pids = set()
    if not process or run is None:
        return pids
    for entry in run.findall("./processes/process"):
        if process in (entry.get("name"), Path(entry.get("path", "")).name):
            pid = entry.get("pid", "")
            if pid.isdecimal():
                pids.add(pid)
    for target in run.findall("./info/target/process[@type='launched']"):
        pid = target.get("pid", "")
        if not pid.isdecimal():
            continue
        name = target.get("name", "")
        if process in (name, Path(target.get("path", "")).name):
            pids.add(pid)
        if not re.fullmatch(r"python(?:[0-9.]+)?", name, re.I):
            continue
        # metal_trace_record.py registers the process group, then execs
        # COMMAND in place. Instruments can retain the pre-exec name.
        try:
            args = shlex.shlex(target.get("arguments", ""), posix=True)
            args.whitespace_split = True
            args.commenters = ""
            argv = list(islice(args, 7))
        except ValueError:
            continue
        if (len(argv) == 7 and argv[:2] == ["-I", "-B"]
                and Path(argv[2]).name == "metal_trace_record.py" and argv[3] == "--target"
                and Path(argv[6]).name == process):
            pids.add(pid)
    return pids


def intervals(path, process=None, schema=None, run=None, *, decode=False):
    with path.open("rb") as stream:
        elements = xml_elements(stream, InputBudget(192), 4_000_000, rows=300_000,
                                references=500_000, detach=True)
        yield from read_intervals(elements, process, schema, process_pids(run, process), decode=decode)


def read_intervals(elements, process, schema, pids=(), *, decode=False):
    """Resolve Instruments id/ref cells and column mnemonics, retaining raw ns."""
    refs, columns = {}, []

    def resolve(cell):
        if "ref" not in cell.attrib:
            return cell
        if cell.get("ref") not in refs:
            raise ValueError("unresolved Instruments reference")
        return refs[cell.get("ref")]

    def nanoseconds(fields, *keys):
        for key in keys:
            if key in fields:
                cell, unit = fields[key]
                raw = (cell.text or "").strip()
                if all(not u or u.lower() in ("ns", "nanoseconds") for u in (unit, cell.get("unit"))):
                    if re.fullmatch(r"[0-9]{1,20}", raw) and int(raw) < 2**64 - 1:
                        return int(raw)
        return None

    def label(fields, *keys):
        for key in keys:
            if key in fields:
                cell, _ = fields[key]
                # A formatted event label appends process IDs and addresses
                # after the actual command label. Group on the latter alone.
                if cell.tag == "formatted-label" and len(cell) and cell[0].tag == "string":
                    cell = resolve(cell[0])
                value = (cell.text or "").strip() or cell.get("fmt", "").strip()
                if value:
                    return value
        return ""

    def identity(fields):
        display = label(fields, "process", "process-name")
        match = re.fullmatch(r"(.*) \(([0-9]+)\)", display)
        name, pid = match.groups() if match else (display, "")
        if "process" in fields:
            child = fields["process"][0].find("pid")
            if child is not None:
                pid = (resolve(child).text or "").strip() or pid
        return name, pid

    nodes = schemas = 0
    seen = set()
    emitted = False
    for elem in elements:
        if elem.tag == "node":
            nodes += 1
        if "id" in elem.attrib:
            if elem.attrib["id"] in refs:
                raise ValueError("duplicate Instruments reference")
            refs[elem.attrib["id"]] = elem
        if elem.tag == "schema":
            schemas += 1
            allowed = (SHADERS,) if schema == SHADERS else SCHEMAS
            if schemas > 1 or elem.get("name") not in allowed or (
                    schema is not None and elem.get("name") != schema):
                raise ValueError("unexpected Instruments schema")
            columns = [(col.findtext("mnemonic") or "", col.get("unit") or col.findtext("unit"))
                       for col in elem.findall("col")]
        if elem.tag != "row":
            continue
        fields = {}
        for i, cell in enumerate(elem):
            name, unit = columns[i] if i < len(columns) else ("", None)
            fields[(name or cell.tag).lower()] = resolve(cell), unit
        elem.clear()
        app, pid = identity(fields)
        display = f"{app} ({pid})" if pid else app
        if display:
            seen.add(display)
        if process and process not in (app, pid, display) and pid not in pids:
            continue
        channel = label(fields, "channel-name", "gpu-channel-name")
        if channel and "compute" not in channel.lower():
            continue
        if schema == SHADERS and not channel and label(fields, "shader-type").lower() not in ("compute", "kernel"):
            continue
        start = nanoseconds(fields, "gpu-start-time", "gpu-start", "start", "start-time", "timestamp")
        duration = nanoseconds(fields, "gpu-duration", "duration", "gpu-time")
        name = label(fields, "name", "label", "pso-label") if schema == SHADERS else label(fields, *LABELS)
        if re.search(r"\bBlit Command\b", name):
            continue
        if decode and schema == ENCODERS:
            # Dropping an unlabelled buffer would move the prefill boundary.
            if start is None or not duration:
                raise ValueError("Invalid compute encoder timing in decode window")
            name = name or "Compute"
        if start is None or not duration or not name:
            continue
        buffer_start = nanoseconds(fields, "command-buffer-start", "command-buffer-start-time",
                                   "cmdbuffer-start")
        args = {}
        if app:
            args["process"] = app
        if pid:
            args["pid"] = pid
        if decode:
            args["gpu"] = label(fields, "gpu")
        keys = (("label", "pso-label", "shader-type") if schema == SHADERS
                else ("cmdbuffer-id", "encoder-id", "gpu-submission-id"))
        for key in keys:
            value = label(fields, key)
            if value:
                args[key] = value
        emitted = True
        yield start, duration, name, buffer_start, args
    if nodes != 1 or (schema is not None and schemas != 1):
        raise ValueError("expected one Instruments node with the selected schema")
    if not emitted:
        target = f" for --process {process!r}" if process else ""
        found = ", ".join(sorted(seen)) or "<none>"
        if schema == SHADERS:
            raise ValueError(f"No labelled compute samples in {SHADERS}{target}. Processes found: {found}. "
                             "Check that Shader Timeline was enabled in Metal Application recording options.")
        raise ValueError(f"No labelled GPU compute intervals with raw start and duration in ns{target}. "
                         f"Processes found: {found}. Use an exact name or PID.")


def convert(table, output, merge=None, top=20, process=None, schema=None, run=None, *, encoders=None):
    rows = sorted(intervals(table, process, schema, run, decode=encoders is not None), key=lambda row: row[0])
    track, category = "Metal encoders (xctrace)", "Metal encoder"
    if schema == SHADERS:
        track, category = "Metal shader samples (xctrace)", "Metal shader sample"
    elif schema and schema != ENCODERS:
        track, category = "Metal execution (xctrace)", "Metal"
    document = {"traceEvents": []}
    anchor = 0
    origin = rows[0][0]
    if merge:
        document = json.loads(InputBudget(64).read(merge))
        if (not isinstance(document, dict) or not isinstance(document.get("traceEvents"), list)
                or not all(isinstance(e, dict) for e in document["traceEvents"])):
            raise ValueError("Expected a SARAGOSSA_TRACE_CHROME document with traceEvents")
    window = None
    if encoders is not None:
        compute = intervals(encoders, process, ENCODERS, run, decode=True)
        window = decode_window(rows, sorted(compute, key=lambda row: row[0]), document["traceEvents"], run)
        rows, origin, anchor = window.rows, window.origin, window.anchor
    elif merge:
        anchor = min((e["ts"] for e in document["traceEvents"]
                      if e.get("pid") == 2 and e.get("ph") == "X" and e.get("cat") not in ("GPU section", "GPU untracked")
                      and isinstance(e.get("ts"), (float, int))), default=None)
        if anchor is None:
            raise ValueError("No GPU command buffer in the Chrome trace. Omit --merge for a "
                             "standalone trace or capture with SARAGOSSA_TRACE_GPU_SECTIONS=1.")
        # Some Xcode versions expose only the first compute interval.
        if rows[0][3] is not None and rows[0][3] <= origin:
            origin = rows[0][3]
        else:
            print("No command buffer start column. Aligning the first compute interval "
                  "to the first Chrome GPU buffer.", file=sys.stderr)
    events = document["traceEvents"]
    totals = defaultdict(lambda: [0, 0])
    ends = []
    for start, duration, name, _, args in rows:
        # Keep overlapping intervals visible, even when they cross in Perfetto.
        if ends and ends[0][0] <= start:
            _, lane = heapq.heappop(ends)
        else:
            lane = len(ends)
            events.append({"ph": "M", "pid": 3, "tid": lane + 1, "name": "thread_name",
                           "args": {"name": track}})
        heapq.heappush(ends, (start + duration, lane))
        events.append({"ph": "X", "cat": category, "pid": 3, "tid": lane + 1, "name": name, "args": args,
                       "ts": anchor + (start - origin) / 1000, "dur": duration / 1000})
        if not window:
            totals[name][0] += duration
            totals[name][1] += 1
    with atomic_outputs(output) as (stream,):
        json.dump(document, stream, allow_nan=False, separators=(",", ":"))
        stream.write("\n")
    if schema == SHADERS:
        print("Shader Timeline estimates GPU time. Sample intervals do not count dispatches.", file=sys.stderr)
        if window:
            window.report(top)
            return
        print(" sampled ms     rows  shader / label")
    else:
        if any("Compute Command" in name for name in totals):
            print("Warning: generic compute command labels can cover multiple kernels.", file=sys.stderr)
        print("   total ms     rows  label")
    for name in sorted(totals, key=lambda n: (-totals[n][0], n))[:top]:
        ns, count = totals[name]
        print(f"{ns / 1e6:11.6f} {count:8}  {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--merge", type=Path, help="existing SARAGOSSA_TRACE_CHROME file")
    parser.add_argument("--process", help="exact process name, launch executable name, PID or 'name (PID)'")
    parser.add_argument("--shader-timeline", action="store_true",
                        help="require sampled compute shader intervals instead of encoder intervals")
    parser.add_argument("--window", choices=("decode",),
                        help="restrict Shader Timeline to Flash-Next AR steps (implies --shader-timeline)")
    parser.add_argument("--run", type=int, help="Instruments run number from the TOC")
    parser.add_argument("--top", type=int, default=20)
    args = parser.parse_args()
    if args.top < 1:
        parser.error("--top must be positive")
    try:
        check_outputs([args.trace] + ([args.merge] if args.merge else []), args.output)
        with tempfile.TemporaryDirectory() as tmp:
            encoders = Path(tmp) / "encoders.xml" if args.window else None
            table, schema, run = export(args.trace, Path(tmp), args.run,
                                        shader_timeline=args.shader_timeline, encoders=encoders)
            convert(table, args.output, args.merge, args.top, args.process, schema, run, encoders=encoders)
    except (OSError, ValueError, LimitExceeded, ET.ParseError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Conversion failed: {error}\n")


if __name__ == "__main__":
    main()
