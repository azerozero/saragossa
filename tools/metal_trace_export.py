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
from xml.parsers import expat

sys.path.insert(0, str(Path(__file__).resolve().parent))
from perf_io import atomic_outputs, InputBudget, LimitExceeded

MAX_ELEMENTS = 250_000
MAX_TABLES = 32
KERNEL_FIELDS = ("kernel-name", "kernel", "function-name", "metal-function", "compute-function",
                 "pipeline-state-name")


def xml_elements(stream, budget, elements, rows=250_000, references=250_000, *, detach=False):
    """Expat decodes the declaration before invoking any entity handler."""
    parser = expat.ParserCreate()
    tree, stack, ready = ET.TreeBuilder(), [], []

    def refuse(*_):
        raise ValueError("unexpected XML document type or entity")

    def start(name, attrs):
        nonlocal elements, rows, references
        elements -= 1
        rows -= name == "row"
        references -= ("id" in attrs) + ("ref" in attrs)
        if min(elements, rows, references) < 0 or len(stack) >= 128:
            raise LimitExceeded("XML element, row, reference or depth limit exceeded")
        if (detach and ("id" in attrs or "ref" in attrs) and name != "node"
                and not any(parent.tag == "node" for parent in stack)):
            raise ValueError("Instruments reference outside selected node")
        if detach and name in ("schema", "row") and (not stack or stack[-1].tag != "node"):
            raise ValueError("Instruments schema or row outside selected node")
        stack.append(tree.start(name, attrs))

    def end(name):
        elem = tree.end(name)
        stack.pop()
        if detach and name == "row" and stack:
            stack[-1].remove(elem)
        ready.append(elem)

    parser.StartDoctypeDeclHandler = parser.EntityDeclHandler = refuse
    parser.ExternalEntityRefHandler = parser.UnparsedEntityDeclHandler = refuse
    parser.StartElementHandler, parser.EndElementHandler = start, end
    parser.CharacterDataHandler = tree.data
    try:
        while True:
            chunk = stream.read(64 * 1024)
            budget.charge(len(chunk))
            parser.Parse(chunk, not chunk)
            yield from ready
            ready.clear()
            if not chunk:
                tree.close()
                return
    except expat.ExpatError as error:
        raise ET.ParseError(str(error)) from error


def parse_xml(data):
    for root in xml_elements(io.BytesIO(data), InputBudget(64), MAX_ELEMENTS):
        pass
    return root


def select_run(toc, number=None):
    """Select one run by its TOC number (one-based position if absent)."""
    runs = toc.findall("./run")
    if len(runs) > 1 and number is None:
        raise ValueError("multiple Instruments runs, specify --run NUMBER")
    choices = [(i, r) for i, r in enumerate(runs, 1)
               if number is None or r.get("number", str(i)) == str(number)]
    if len(choices) != 1:
        raise ValueError("no unique Instruments run selected")
    i, run = choices[0]
    value = run.get("number")
    if value is not None and not re.fullmatch(r"[0-9]+", value):
        raise ValueError("invalid Instruments run number")
    predicate = f'@number="{value}"' if value else str(i)
    return run, f"/trace-toc/run[{predicate}]/data"


def table_xpath(run, base, schema):
    matches = [t for t in run.findall("./data/table") if t.get("schema") == schema]
    if len(matches) != 1 or not re.fullmatch(r"[a-zA-Z0-9_.-]+", schema):
        raise ValueError(f"no unique Instruments table for {schema}")
    return f'{base}/table[@schema="{schema}"]'


def candidates(toc):
    """Only interpolate schema identifiers advertised by the local TOC."""
    seen = set()
    run = toc if toc.tag == "run" else select_run(toc)[0]
    for table in run.findall("./data/table"):
        name = table.get("schema", "")
        if (re.fullmatch(r"[a-zA-Z0-9_.-]+", name) and name not in seen
                and re.search(r"gpu|metal", name, re.I)
                and re.search(r"kernel|compute|dispatch|function|interval|command|execution", name, re.I)):
            seen.add(name)
            yield name


def summarize(root, schema):
    """Use raw nanoseconds, never formatted values or CPU encoder lifetimes."""
    totals = defaultdict(lambda: {"calls": 0, "gpu_ns": 0})
    for node in root.iter("node"):
        refs = {}
        for elem in node.iter():
            if "id" in elem.attrib:
                if elem.attrib["id"] in refs:
                    raise ValueError("duplicate Instruments reference")
                refs[elem.attrib["id"]] = elem
        columns = node.findall("./schema/col")
        for row in node.findall("row"):
            fields = {}
            for index, cell in enumerate(row):
                if "ref" in cell.attrib:
                    if cell.get("ref") not in refs:
                        raise ValueError("unresolved Instruments reference")
                    cell = refs[cell.get("ref")]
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


def export(trace, directory, number=None):
    directory.mkdir(parents=True, exist_ok=False)
    budget = InputBudget(64)

    def xml(filename, *options):
        dest = directory / filename
        subprocess.run(["xcrun", "xctrace", "export", "--input", str(trace),
                        "--output", str(dest), *options], check=True)
        return parse_xml(budget.read(dest))

    toc = xml("toc.xml", "--toc")
    result = {"schema": None, "kernels": []}
    if toc.findall("./run") or number is not None:
        run, base = select_run(toc, number)
        schemas = candidates(run)
    else:
        schemas = ()
    for index, schema in enumerate(schemas):
        if index >= MAX_TABLES:
            raise LimitExceeded(f"more than {MAX_TABLES} candidate tables")
        xpath = table_xpath(run, base, schema)
        try:
            root = xml(f"table-{index}.xml", "--xpath", xpath)
            nodes = list(root.iter("node"))
            if len(nodes) != 1 or [s.get("name") for s in nodes[0].findall("schema")] != [schema]:
                raise ValueError("unexpected Instruments table or schema")
            rows = summarize(root, schema)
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
    parser.add_argument("--run", type=int)
    args = parser.parse_args()
    try:
        export(args.trace, args.directory, args.run)
    except (OSError, ValueError, LimitExceeded, ET.ParseError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Export failed: {error}\n")
