"""Convert one Instruments GPU execution intervals table to Chrome trace JSON."""

import argparse
from collections import defaultdict
import heapq
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metal_trace_export import KERNEL_FIELDS, parse_xml, select_run, table_xpath, xml_elements
from perf_io import atomic_outputs, check_outputs, InputBudget, LimitExceeded

SCHEMAS = ("metal-gpu-execution-intervals", "gpu-execution-intervals", "metal-gpu-intervals")
TRACK = "Metal kernels (xctrace)"
LABELS = (*KERNEL_FIELDS, "pipeline-name", "pipeline-state", "pipeline", "pipeline-label", "pso-label",
          "label", "event-label", "formatted-label")


def export(trace, directory, number=None):
    """Export exactly one table. Counter intervals alone can exceed 100 MiB."""
    command = ["xcrun", "xctrace", "export", "--input", str(trace), "--output"]
    toc = directory / "toc.xml"
    subprocess.run([*command, str(toc), "--toc"], check=True)
    run, base = select_run(parse_xml(InputBudget(4).read(toc)), number)
    schemas = {t.get("schema") for t in run.findall("./data/table")
               if t.get("schema")}
    schema = next((name for name in SCHEMAS if name in schemas), None)
    if not schema:
        raise ValueError("No GPU execution intervals table. Available schemas (xctrace export --toc): "
                         + (", ".join(sorted(schemas)) or "<none>"))
    table = directory / "gpu.xml"
    xpath = table_xpath(run, base, schema)
    subprocess.run([*command, str(table), "--xpath", xpath], check=True)
    return table, schema


def intervals(path, process=None, schema=None):
    with path.open("rb") as stream:
        elements = xml_elements(stream, InputBudget(192), 4_000_000, rows=300_000,
                                references=500_000, detach=True)
        yield from read_intervals(elements, process, schema)


def read_intervals(elements, process, schema):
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

    nodes = schemas = 0
    for elem in elements:
        if elem.tag == "node":
            nodes += 1
        if "id" in elem.attrib:
            if elem.attrib["id"] in refs:
                raise ValueError("duplicate Instruments reference")
            refs[elem.attrib["id"]] = elem
        if elem.tag == "schema":
            schemas += 1
            if schemas > 1 or elem.get("name") not in SCHEMAS or (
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
        if process and label(fields, "process", "process-name").split(" (")[0] != process:
            continue
        channel = label(fields, "channel-name", "gpu-channel-name")
        if channel and "compute" not in channel.lower():
            continue
        start = nanoseconds(fields, "gpu-start-time", "gpu-start", "start", "start-time", "timestamp")
        duration = nanoseconds(fields, "gpu-duration", "duration", "gpu-time")
        name = label(fields, *LABELS)
        if start is None or not duration or not name or re.search(r"\bBlit Command\b", name):
            continue
        buffer_start = nanoseconds(fields, "command-buffer-start", "command-buffer-start-time",
                                   "cmdbuffer-start")
        yield start, duration, name, buffer_start
    if nodes != 1 or (schema is not None and schemas != 1):
        raise ValueError("expected one Instruments node with the selected schema")


def convert(table, output, merge=None, top=20, process=None, schema=None):
    rows = sorted(intervals(table, process, schema), key=lambda row: row[0])
    if not rows:
        raise ValueError("No labelled GPU compute intervals with raw start and duration in ns. "
                         "Check the process filter and the recording in Instruments.")
    document = {"traceEvents": []}
    anchor = 0
    origin = rows[0][0]
    if merge:
        document = json.loads(InputBudget(64).read(merge))
        if not isinstance(document, dict) or not isinstance(document.get("traceEvents"), list):
            raise ValueError("Expected a SARAGOSSA_TRACE_CHROME document with traceEvents")
        anchor = min((e["ts"] for e in document["traceEvents"]
                      if e.get("pid") == 2 and e.get("ph") == "X" and e.get("cat") not in ("GPU section", "GPU untracked")
                      and isinstance(e.get("ts"), (float, int))), default=None)
        if anchor is None:
            raise ValueError("No GPU command buffer in the Chrome trace")
        # Some Xcode versions expose only the first compute interval.
        if rows[0][3] is not None and rows[0][3] <= origin:
            origin = rows[0][3]
        else:
            print("No command buffer start column. Aligning the first compute interval "
                  "to the first Chrome GPU buffer.", file=sys.stderr)
    events = document["traceEvents"]
    totals = defaultdict(lambda: [0, 0])
    ends = []
    for start, duration, name, _ in rows:
        # Keep overlapping dispatches visible, even when they cross in Perfetto.
        if ends and ends[0][0] <= start:
            _, lane = heapq.heappop(ends)
        else:
            lane = len(ends)
            events.append({"ph": "M", "pid": 3, "tid": lane + 1, "name": "thread_name",
                           "args": {"name": TRACK}})
        heapq.heappush(ends, (start + duration, lane))
        events.append({"ph": "X", "cat": "Metal", "pid": 3, "tid": lane + 1, "name": name,
                       "ts": anchor + (start - origin) / 1000, "dur": duration / 1000})
        totals[name][0] += duration
        totals[name][1] += 1
    with atomic_outputs(output) as (stream,):
        json.dump(document, stream, allow_nan=False, separators=(",", ":"))
        stream.write("\n")
    if any("Compute Command" in name for name in totals):
        print("Warning: generic compute command labels can cover multiple kernels.", file=sys.stderr)
    print("   total ms    count  pipeline / label")
    for name in sorted(totals, key=lambda n: (-totals[n][0], n))[:top]:
        ns, count = totals[name]
        print(f"{ns / 1e6:11.6f} {count:8}  {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--merge", type=Path, help="existing SARAGOSSA_TRACE_CHROME file")
    parser.add_argument("--process", help="exact process name, without PID")
    parser.add_argument("--run", type=int, help="Instruments run number from the TOC")
    parser.add_argument("--top", type=int, default=20)
    args = parser.parse_args()
    if args.top < 1:
        parser.error("--top must be positive")
    try:
        check_outputs([args.trace] + ([args.merge] if args.merge else []), args.output)
        with tempfile.TemporaryDirectory() as tmp:
            table, schema = export(args.trace, Path(tmp), args.run)
            convert(table, args.output, args.merge, args.top, args.process, schema)
    except (OSError, ValueError, LimitExceeded, ET.ParseError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Conversion failed: {error}\n")


if __name__ == "__main__":
    main()
