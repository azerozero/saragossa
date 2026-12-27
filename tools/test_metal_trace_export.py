"""Offline XML examples. Never invoke Instruments or launch a process."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metal_trace_export import candidates, export, summarize
from perf_io import LimitExceeded


class ExportTests(unittest.TestCase):
    def test_select_toc_schemas_once(self):
        toc = ET.fromstring("""<trace-toc><run><data>
            <table schema="cpu-intervals"/><table schema="metal-gpu-intervals"/>
            <table schema="metal-gpu-intervals"/><table schema="gpu-kerneL'"/>
            <table schema="metal-compute-dispatch"/>
            </data></run></trace-toc>""")
        self.assertEqual(list(candidates(toc)), ["metal-gpu-intervals", "metal-compute-dispatch"])

    def test_mnemonics_references_and_raw_time(self):
        root = ET.fromstring("""<trace-query-result><node><schema>
            <col><mnemonic>kernel-name</mnemonic></col>
            <col><mnemonic>duration</mnemonic></col></schema>
            <row><str id="1">mix</str><duration fmt="1.00 µs" id="2">999</duration></row>
            <row><str ref="1"/><duration ref="2"/></row>
            <row><str>copy</str><duration>45</duration></row>
            <row><str>bad</str><duration fmt="4 ms"/></row>
            <row><str>formatted</str><duration fmt="44"/></row>
            <row><str>wrong units</str><duration unit="ms">15</duration></row>
            </node></trace-query-result>""")
        self.assertEqual(summarize(root, "metal-gpu-intervals"), [
            {"kernel": "mix", "calls": 2, "gpu_ns": 1998},
            {"kernel": "copy", "calls": 1, "gpu_ns": 45}])
        self.assertEqual(summarize(root, "metal-command-buffer"), [])

    def test_export_toc_and_first_usable_table(self):
        def synthetic_export(command, check):
            self.assertTrue(check)
            self.assertEqual(command[:4], ["xcrun", "xctrace", "export", "--input"])
            output = Path(command[command.index("--output") + 1])
            if command[-1] == "--toc":
                output.write_text('<trace-toc><run><data><table schema="metal-gpu-command-buffer"/><table schema="metal-gpu-intervals"/>'
                                  '<table schema="metal-gpu-kernel"/></data></run></trace-toc>')
            else:
                self.assertEqual(command[-2], "--xpath")
                if "metal-gpu-command-buffer" in command[-1]:
                    output.write_text('<node><schema name="metal-gpu-command-buffer"/>'
                                      '<row><kernel>cpu</kernel><duration>44</duration></row></node>')
                elif "metal-gpu-intervals" in command[-1]:
                    output.write_text('<node><schema name="metal-gpu-intervals"/>'
                                      '<row><kernel>formatted</kernel><duration fmt="44"/></row></node>')
                else:
                    self.assertIn('schema="metal-gpu-kernel"', command[-1])
                    output.write_text('<trace-query-result><node><schema name="metal-gpu-kernel"/>'
                                      "<row><kernel>add</kernel>"
                                      "<gpu-time>90</gpu-time></row></node></trace-query-result>")

        with tempfile.TemporaryDirectory() as temp, patch("metal_trace_export.subprocess.run", synthetic_export):
            dest = Path(temp) / "export"
            export(Path("example.trace"), dest)
            self.assertEqual(json.loads((dest / "summary.json").read_text()), {
                "schema": "metal-gpu-kernel", "kernels": [{"kernel": "add", "gpu_ns": 90, "calls": 1}]})
            with self.assertRaises(FileExistsError):
                export(Path("example.trace"), dest)

    def test_xml_element_limit_and_no_partial_summary(self):
        def too_large(command, check):
            output = Path(command[command.index("--output") + 1])
            output.write_bytes(b"<node>" + b"<row/>" * 1000 + b"</node>")

        with tempfile.TemporaryDirectory() as temp, patch("metal_trace_export.MAX_ELEMENTS", 1000), \
                patch("metal_trace_export.subprocess.run", too_large):
            dest = Path(temp) / "export"
            with self.assertRaises(LimitExceeded):
                export(Path("example.trace"), dest)
            self.assertFalse((dest / "summary.json").exists())

    def test_references_are_local_to_one_table(self):
        for xml in ('<node><row><str id="1"/><str id="1"/></row></node>',
                    '<root><str id="1"/><node><row><str ref="1"/></row></node></root>'):
            with self.assertRaisesRegex(ValueError, "reference"):
                summarize(ET.fromstring(xml), "metal-gpu-intervals")

    def test_no_invented_kernel_names(self):
        root = ET.fromstring("""<trace-query-result><node>
            <row><label>buffer</label><gpu-duration>30</gpu-duration></row>
            </node></trace-query-result>""")
        self.assertEqual(summarize(root, "gpu-command"), [])


if __name__ == "__main__":
    unittest.main()
