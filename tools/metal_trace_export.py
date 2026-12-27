"""Export the first usable per-kernel GPU table from an Instruments trace."""

import argparse
from collections import defaultdict
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parent))
from perf_io import atomic_outputs, InputBudget, LimitExceeded

MAX_ELEMENTS = 250_000
MAX_TABLES = 32
KERNEL_FIELDS = ("kernel-name", "kernel", "function-name", "metal-function", "compute-function",
                 "pipeline-state-name")


def parse_xml(data):
    # Bound the tree (including the id/ref index) during parsing.
    if b"<!DOCTYPE" in data:
        raise ValueError("unexpected XML document type")
    parser = ET.iterparse(io.BytesIO(data), events=("start",))
    for count, _ in enumerate(parser, 1):
        if count > MAX_ELEMENTS:
            raise LimitExceeded(f"more than {MAX_ELEMENTS} XML elements")
    return parser.root


def candidates(toc):
    """Only interpolate schema identifiers advertised by the local TOC."""
    seen = set()
    for table in toc.findall("./run/data/table"):
        name = table.get("schema", "")
        if (re.fullmatch(r"[a-zA-Z0-9_.-]+", name) and name not in seen
                and re.search(r"gpu|metal", name, re.I)
                and re.search(r"kernel|compute|dispatch|function|interval|command|execution", name, re.I)):
            seen.add(name)
            yield name


def summarize(root, schema):
    """Use raw nanoseconds, never formatted values or CPU encoder lifetimes."""
    refs = {e.attrib["id"]: e for e in root.iter() if "id" in e.attrib}
    totals = defaultdict(lambda: {"calls": 0, "gpu_ns": 0})
    for node in root.iter("node"):
        columns = node.findall("./schema/col")
        for row in node.findall("row"):
            fields = {}
            for index, cell in enumerate(row):
                cell = refs.get(cell.get("ref"), cell)
                col = columns[index] if index < len(columns) else None
                mnemonic = col.findtext("mnemonic", "") if col is not None else ""
                name = (mnemonic or cell.tag).lower()
                raw = (cell.text or "").strip()
                if name in KERNEL_FIELDS:
                    fields[name] = raw or cell.get("fmt", "")
                    continue
                # Only this interval schema defines a generic duration as
                # device time. Command-buffer lifetimes can include CPU time.
                if name not in ("gpu-duration", "gpu-time") and not (
                        schema == "metal-gpu-intervals" and name == cell.tag == "duration"):
                    continue
                units = [cell.get("unit")]
                if col is not None:
                    units.extend([col.get("unit"), col.findtext("unit")])
                if any(unit and unit.lower() not in ("ns", "nanoseconds") for unit in units):
                    continue
                if re.fullmatch(r"[0-9]{1,20}", raw) and 0 < int(raw) < 2**64 - 1:
                    fields[name] = int(raw)
            kernel = next((fields[key] for key in KERNEL_FIELDS if fields.get(key)), None)
            duration = fields.get("gpu-duration") or fields.get("gpu-time") or fields.get("duration")
            if kernel and duration:
                totals[kernel]["calls"] += 1
                totals[kernel]["gpu_ns"] += duration
    return [{"kernel": name, **stats} for name, stats in
            sorted(totals.items(), key=lambda item: (-item[1]["gpu_ns"], item[0]))]


def export(trace, directory):
    directory.mkdir(parents=True, exist_ok=False)
    budget = InputBudget(64)

    def xml(filename, *options):
        dest = directory / filename
        subprocess.run(["xcrun", "xctrace", "export", "--input", str(trace),
                        "--output", str(dest), *options], check=True)
        return parse_xml(budget.read(dest))

    toc = xml("toc.xml", "--toc")
    result = {"schema": None, "kernels": []}
    for index, schema in enumerate(candidates(toc)):
        if index >= MAX_TABLES:
            raise LimitExceeded(f"more than {MAX_TABLES} candidate tables")
        xpath = f'/trace-toc/run/data/table[@schema="{schema}"]'
        try:
            rows = summarize(xml(f"table-{index}.xml", "--xpath", xpath), schema)
        except (subprocess.CalledProcessError, ET.ParseError) as error:
            print(f"Skipping {schema}: {error}", file=sys.stderr)
            continue
        if rows:
            result = {"schema": schema, "kernels": rows}
            break  # Multiple Instruments tables can cover the same dispatches.
    if not result["kernels"]:
        print("No usable per-kernel GPU durations. Inspect toc.xml and the trace in Instruments.",
              file=sys.stderr)
    with atomic_outputs(directory / "summary.json") as (summary,):
        json.dump(result, summary, indent=2)
        summary.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    try:
        export(args.trace, args.directory)
    except (OSError, ValueError, LimitExceeded, ET.ParseError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Export failed: {error}\n")
