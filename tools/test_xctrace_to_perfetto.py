"""Offline Metal System Trace fixture. No Instruments or device required."""

from contextlib import redirect_stdout, redirect_stderr
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import xctrace_to_perfetto as tool

TOC = """<trace-toc><run><data><table schema="metal-gpu-counter-intervals"/>
<table schema="metal-gpu-intervals"/><table schema="cpu-intervals"/></data></run></trace-toc>"""
TABLE = """<trace-query-result><node><schema name="metal-gpu-intervals">
<col><mnemonic>start</mnemonic></col><col><mnemonic>duration</mnemonic></col>
<col><mnemonic>channel-name</mnemonic></col><col><mnemonic>event-label</mnemonic></col>
<col><mnemonic>process</mnemonic></col><col><mnemonic>pipeline-name</mnemonic></col>
<col><mnemonic>command-buffer-start</mnemonic></col></schema>
<row><start-time>9000</start-time><duration id="1" fmt="2 µs">1999</duration>
<gpu-channel-name id="2">Compute</gpu-channel-name>
<formatted-label id="3"><string id="4">mix</string></formatted-label>
<process id="5" fmt="saragossa (123)"/></row>
<row><start-time>1000</start-time><duration ref="1"/><gpu-channel-name ref="2"/>
<formatted-label ref="3"/><process ref="5"/><str/><start-time>500</start-time></row>
<row><start-time>2000</start-time><duration>2222</duration><gpu-channel-name ref="2"/>
<formatted-label><string ref="4"/></formatted-label><process ref="5"/><str>argmax</str></row>
<row><start-time>30</start-time><duration>100</duration><gpu-channel-name>Vertex</gpu-channel-name>
<formatted-label ref="3"/><process ref="5"/></row>
<row><start-time>40</start-time><duration ref="1"/><gpu-channel-name ref="2"/>
<formatted-label ref="3"/><process fmt="other (456)"/></row>
<row><start-time>50</start-time><duration unit="ms">15</duration><gpu-channel-name ref="2"/>
<formatted-label ref="3"/><process ref="5"/></row>
</node></trace-query-result>"""


class ConversionTests(unittest.TestCase):
    def test_select_merge_and_rank(self):
        def fake_export(command, check):
            self.assertTrue(check)
            self.assertEqual(command[:3], ["xcrun", "xctrace", "export"])
            dest = Path(command[command.index("--output") + 1])
            if command[-1] == "--toc":
                dest.write_text(TOC)
            else:
                self.assertEqual(command[-2:], ["--xpath", '/trace-toc/run[1]/data/table[@schema="metal-gpu-intervals"]'])
                dest.write_text(TABLE)

        with tempfile.TemporaryDirectory() as tmp, patch.object(tool.subprocess, "run", side_effect=fake_export) as run:
            source, out = Path(tmp) / "trace.json", Path(tmp) / "merged.json"
            original = [{"ph": "X", "pid": 1, "ts": 0}, {"ph": "X", "pid": 2, "ts": 42.5}]
            original.append({"ph": "X", "pid": 2, "ts": 2, "cat": "GPU untracked"})
            source.write_text(json.dumps({"traceEvents": original}))
            args = ["convert", "fixture.trace", "--merge", str(source), "--process", "saragossa",
                    "-o", str(out), "--top", "1"]
            with patch.object(sys, "argv", args), redirect_stdout(io.StringIO()) as table:
                tool.main()
            self.assertEqual(run.call_count, 2)
            events = json.loads(out.read_text())["traceEvents"]
            self.assertEqual(events[:3], original)
            self.assertEqual(events[3]["args"]["name"], "Metal kernels (xctrace)")
            spans = [e for e in events[3:] if e["ph"] == "X"]
            self.assertEqual([(e["name"], e["ts"], e["dur"]) for e in spans],
                             [("mix", 43, 1.999), ("argmax", 44, 2.222), ("mix", 51, 1.999)])
            self.assertNotEqual(spans[0]["tid"], spans[1]["tid"])
            self.assertEqual(table.getvalue().splitlines()[1].split(), ["0.003998", "2", "mix"])
            self.assertNotIn("argmax", table.getvalue())

    def test_missing_schema_stops_after_toc(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(tool.subprocess, "run") as run:
            (Path(tmp) / "toc.xml").write_text(TOC.replace("metal-gpu-intervals", "metal-driver-intervals"))
            with self.assertRaisesRegex(ValueError, "Available schemas.*cpu-intervals.*metal-gpu-counter-intervals"):
                tool.export(Path("fixture.trace"), Path(tmp))
            run.assert_called_once()

    def test_dtd_and_entity_rejected_before_expansion(self):
        for encoding in ("utf-8", "utf-16", "utf-16-be"):
            for decl in ('<!DOCTYPE node [<!ENTITY x "expanded">]>',
                         '<!DOCTYPE node SYSTEM "file:///missing">'):
                xml = (" " * 65530 + decl + "<node>&x;</node>").encode(encoding)
                with self.subTest(encoding=encoding, decl=decl):
                    with self.assertRaisesRegex(ValueError, "document type"):
                        tool.parse_xml(xml)
                    with tempfile.TemporaryDirectory() as tmp:
                        path = Path(tmp) / "gpu.xml"
                        path.write_bytes(xml)
                        with self.assertRaisesRegex(ValueError, "document type"):
                            list(tool.intervals(path))

    def test_stream_limits(self):
        xml = b'<node><row><str id="1">mix</str></row></node>'
        for options in (dict(elements=2), dict(rows=0), dict(references=0), dict(mib=0)):
            with self.subTest(options=options), self.assertRaises(tool.LimitExceeded):
                budget = tool.InputBudget(options.pop("mib", 1))
                list(tool.xml_elements(io.BytesIO(xml), budget, **{"elements": 100, **options}))

    def test_select_one_run_and_table(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(tool.subprocess, "run") as run:
            toc = Path(tmp) / "toc.xml"
            toc.write_text(TOC.replace("<run>", '<run number="1"/><run number="3">'))
            with self.assertRaisesRegex(ValueError, "multiple Instruments runs"):
                tool.export(Path("fixture.trace"), Path(tmp))
            path, schema = tool.export(Path("fixture.trace"), Path(tmp), 3)
            self.assertIn('run[@number="3"]', run.call_args.args[0][-1])
            path.write_text(TABLE.replace(schema, "other"))
            with self.assertRaisesRegex(ValueError, "schema"):
                list(tool.intervals(path, schema=schema))
            path.write_text(TABLE.replace("<node>", '<str id="42">outside</str><node>'))
            with self.assertRaisesRegex(ValueError, "reference outside"):
                list(tool.intervals(path, schema=schema))
            path.write_text(TABLE.replace("</trace-query-result>", "<node/></trace-query-result>"))
            with self.assertRaisesRegex(ValueError, "one Instruments node"):
                list(tool.intervals(path, schema=schema))
            toc.write_text(TOC.replace("</data>", f'<table schema="{schema}"/></data>'))
            with self.assertRaisesRegex(ValueError, "unique Instruments table"):
                tool.export(Path("fixture.trace"), Path(tmp))

    def test_standalone_label_only(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as warning:
            xml, out = Path(tmp) / "gpu.xml", Path(tmp) / "out.json"
            xml.write_text("<node><row><start-time>99</start-time><duration>1000</duration>"
                           "<label>Compute Command 0</label></row></node>")
            tool.convert(xml, out)
            span = json.loads(out.read_text())["traceEvents"][-1]
            self.assertEqual((span["ts"], span["dur"]), (0, 1))
            self.assertIn("multiple kernels", warning.getvalue())


if __name__ == "__main__":
    unittest.main()
