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
from test_perfetto_compare import abba, dispatch_trace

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

LAUNCH = """<info><target><process type="launched" name="python3" pid="123"
arguments="-I -B /tools/metal_trace_record.py --target /tmp/ticket /work /bin/saragossa qwen4-greedy"/>
</target></info><processes><process name="python3" pid="123" path="/bin/python3"/>
<process name="worker" pid="456" path="/bin/saragossa"/></processes>"""


def fixture(schema, columns, rows):
    cols = "".join(f"<col><mnemonic>{key}</mnemonic></col>" for key in columns.split())
    return f'<trace-query-result><node><schema name="{schema}">{cols}</schema>{rows}</node></trace-query-result>'


# The first process definition is inside the label. The two ID columns
# share a tag, and the encoder address in the label is a different value.
ENCODERS = fixture("metal-gpu-intervals", """
start duration channel-name frame-number start-latency event-depth event-label state
connection-UUID color process gpu channel-subtitle iosurface-accesses bytes
cmdbuffer-id encoder-id gpu-submission-id""", """
<row><start-time>3000</start-time><duration id="1">1800</duration>
<gpu-channel-name id="2">Compute</gpu-channel-name><gpu-frame-number>1</gpu-frame-number>
<duration>400</duration><metal-nesting-level>0</metal-nesting-level>
<formatted-label id="3" fmt="Command Buffer 0:Compute Command 0  (python3 (123)) 0xab">
<string id="4">Command Buffer 0:Compute Command 0</string><narrative-text> </narrative-text>
<string/><narrative-text> (</narrative-text><process id="5" fmt="python3 (123)">
<pid id="6">123</pid><device-session/></process><narrative-text>) </narrative-text>
<metal-encoder-id fmt="0xab">171</metal-encoder-id></formatted-label>
<gpu-state>Active</gpu-state><connection-uuid64>4</connection-uuid64><render-buffer-depth>3</render-buffer-depth>
<process ref="5"/><metal-device-name>GPU</metal-device-name><metal-object-label/>
<formatted-label/><size-in-bytes>0</size-in-bytes>
<metal-command-buffer-id id="7" fmt="0x29">41</metal-command-buffer-id>
<metal-command-buffer-id id="8" fmt="0x2a">42</metal-command-buffer-id><uint64>171</uint64></row>
<row><start-time>5000</start-time><duration ref="1"/><gpu-channel-name ref="2"/>
<sentinel/><sentinel/><sentinel/><formatted-label><string ref="4"/></formatted-label>
<sentinel/><sentinel/><sentinel/><process fmt="python3"><pid ref="6"/></process>
<sentinel/><sentinel/><sentinel/><sentinel/><metal-command-buffer-id ref="7"/>
<metal-command-buffer-id ref="8"/><uint64>172</uint64></row>
<row><start-time>7000</start-time><duration ref="1"/><gpu-channel-name ref="2"/>
<sentinel/><sentinel/><sentinel/><formatted-label ref="3"/><sentinel/><sentinel/><sentinel/>
<process fmt="worker (456)"><pid>456</pid></process></row>
<row><start-time>1000</start-time><duration ref="1"/><gpu-channel-name ref="2"/>
<sentinel/><sentinel/><sentinel/><formatted-label><string>Blit Command 0</string></formatted-label>
<sentinel/><sentinel/><sentinel/><process ref="5"/></row>
<row><start-time>9000</start-time><duration ref="1"/><gpu-channel-name ref="2"/>
<sentinel/><sentinel/><sentinel/><formatted-label><string>unrelated</string></formatted-label>
<sentinel/><sentinel/><sentinel/><process fmt="python3 (999)"><pid>999</pid></process></row>
""")

SHADER_COLUMNS = """
start duration name label pso-label event-name shader-type percent-of-kick total-kick-percent
color event-priority process gpu channel-name event-depth connection-UUID"""
SHADER_ROWS = """
<row><start-time>3000</start-time><duration id="1">1800</duration>
<metal-object-label>gemv</metal-object-label><metal-object-label>multiply</metal-object-label>
<metal-object-label id="2" fmt="gemv pipeline"/><gpu-event-name/><metal-object-label>Kernel</metal-object-label>
<percent/><percent/><render-buffer-depth/><metal-workload-priority/>
<process id="3" fmt="python3 (123)"><pid>123</pid></process><metal-device-name>GPU</metal-device-name>
<gpu-channel-name id="4">Compute</gpu-channel-name><metal-nesting-level/><connection-uuid64/></row>
<row><start-time>4000</start-time><duration ref="1"/><sentinel/><sentinel/><metal-object-label ref="2"/>
<sentinel/><sentinel/><sentinel/><sentinel/><sentinel/><sentinel/><process ref="3"/>
<sentinel/><gpu-channel-name ref="4"/><sentinel/><sentinel/></row>
<row><start-time>5000</start-time><duration ref="1"/><metal-object-label>draw</metal-object-label>
<sentinel/><sentinel/><sentinel/><sentinel/><sentinel/><sentinel/><sentinel/><sentinel/>
<process ref="3"/><sentinel/><gpu-channel-name>Vertex</gpu-channel-name><sentinel/><sentinel/></row>
"""


class ConversionTests(unittest.TestCase):
    def test_shader_timeline_selects_samples_without_counting_launches(self):
        def fake_export(command, check):
            output = Path(command[command.index("--output") + 1])
            if "--toc" in command:
                output.write_text(TOC.replace("<run>", "<run>" + LAUNCH).replace(
                    "<data>", '<data><table schema="metal-shader-profiler-intervals"/>'))
            else:
                self.assertIn('table[@schema="metal-shader-profiler-intervals"]', command[-1])
                output.write_text(fixture(tool.SHADERS, SHADER_COLUMNS, SHADER_ROWS))

        with tempfile.TemporaryDirectory() as tmp, patch.object(tool.subprocess, "run", side_effect=fake_export):
            out = Path(tmp) / "samples.json"
            args = ["convert", "fixture.trace", "--shader-timeline", "--process", "saragossa", "-o", str(out)]
            with patch.object(sys, "argv", args), redirect_stdout(io.StringIO()) as table, \
                    redirect_stderr(io.StringIO()) as warning:
                tool.main()
            self.assertIn("sampled ms", table.getvalue())
            self.assertIn("do not count dispatches", warning.getvalue())
            spans = [e for e in json.loads(out.read_text())["traceEvents"] if e["ph"] == "X"]
            self.assertEqual([(e["name"], e["ts"], e["dur"]) for e in spans],
                             [("gemv", 0, 1.8), ("gemv pipeline", 1, 1.8)])
            self.assertEqual(spans[0]["args"]["label"], "multiply")
            self.assertTrue(all(e["cat"] == "Metal shader sample" for e in spans))

    def test_shader_timeline_never_falls_back_to_encoders(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(tool.subprocess, "run") as run:
            (Path(tmp) / "toc.xml").write_text(TOC)
            with self.assertRaisesRegex(ValueError, "No Shader Timeline.*Available schemas"):
                tool.export(Path("fixture.trace"), Path(tmp), shader_timeline=True)
            run.assert_called_once()
            xml, out = Path(tmp) / "gpu.xml", Path(tmp) / "result.json"
            xml.write_text(fixture(tool.SHADERS, SHADER_COLUMNS, ""))
            out.write_text("unchanged")
            with self.assertRaisesRegex(ValueError, "No labelled compute samples.*Shader Timeline"):
                tool.convert(xml, out, schema=tool.SHADERS)
            self.assertEqual(out.read_text(), "unchanged")

    def test_wrapped_launch_and_encoder_ids(self):
        def fake_export(command, check):
            output = Path(command[command.index("--output") + 1])
            output.write_text(TOC.replace("<run>", "<run>" + LAUNCH) if "--toc" in command else ENCODERS)

        with tempfile.TemporaryDirectory() as tmp, patch.object(tool.subprocess, "run", side_effect=fake_export):
            out = Path(tmp) / "result.json"
            args = ["convert", "fixture.trace", "--process", "saragossa", "-o", str(out)]
            with patch.object(sys, "argv", args), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                tool.main()
            spans = [e for e in json.loads(out.read_text())["traceEvents"] if e["ph"] == "X"]
            self.assertEqual([(e["args"]["pid"], e["ts"]) for e in spans], [("123", 0), ("123", 2), ("456", 4)])
            for e in spans[:2]:
                self.assertEqual(e["cat"], "Metal encoder")
                self.assertEqual(e["name"], "Command Buffer 0:Compute Command 0")
                self.assertEqual(e["args"]["cmdbuffer-id"], "41")
                self.assertEqual(e["args"]["encoder-id"], "42")
            self.assertEqual([e["args"]["gpu-submission-id"] for e in spans[:2]], ["171", "172"])

    def test_process_selection_is_exact_and_scoped_to_the_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            xml = Path(tmp) / "gpu.xml"
            xml.write_text(ENCODERS)
            for selector in ("123", "python3 (123)"):
                self.assertEqual(len(list(tool.intervals(xml, selector))), 2)
            self.assertEqual(len(list(tool.intervals(xml, "python3"))), 3)
            direct = tool.parse_xml(b'<run><info><target><process type="launched" name="saragossa" '
                                    b'pid="123"/></target></info></run>')
            self.assertEqual(len(list(tool.intervals(xml, "saragossa", run=direct))), 2)
            for other in (LAUNCH.replace("/bin/saragossa", "/bin/test saragossa"),
                          LAUNCH.replace("metal_trace_record.py", "other.py").split("<processes>")[0], ""):
                run = tool.parse_xml(f"<run>{other}</run>".encode())
                with self.assertRaisesRegex(ValueError, r"--process 'saragossa'.*Processes found: python3 \(123\).*999.*456"):
                    list(tool.intervals(xml, "saragossa", run=run))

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
            self.assertEqual(events[3]["args"]["name"], "Metal encoders (xctrace)")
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

    def test_row_budget_follows_process_selection_and_preserves_shared_cells(self):
        other = ('<row><start>1</start><duration id="1">10</duration>'
                 '<label id="2">mix</label><process fmt="other (99)"/></row>')
        target = ('<row><start>2</start><duration ref="1"/><label ref="2"/>'
                  '<process fmt="python3 (123)"/></row>')
        run = tool.parse_xml(f"<run>{LAUNCH}</run>".encode())
        with tempfile.TemporaryDirectory() as tmp, patch.object(tool, "MAX_DECODE_ROWS", 1):
            xml = Path(tmp) / "gpu.xml"
            xml.write_text(f"<node>{other}{target}</node>")
            rows = list(tool.intervals(xml, "saragossa", run=run, decode=True))
            self.assertEqual([row[:3] for row in rows], [(2, 10, "mix")])
            with self.assertRaisesRegex(tool.LimitExceeded, "matching Instruments rows"):
                list(tool.intervals(xml, decode=True))
            with patch.object(tool, "MAX_EXPORTED_ROWS", 1), self.assertRaisesRegex(
                    tool.LimitExceeded, "XML element"):
                list(tool.intervals(xml, "123", decode=True))
            xml.write_text(f"<node>{other}{target}{target}</node>")
            with self.assertRaisesRegex(tool.LimitExceeded, "matching Instruments rows"):
                list(tool.intervals(xml, "123", decode=True))

    def test_dispatch_budget_covers_twice_the_maximum_xtask_capture(self):
        self.assertLessEqual(2 * (512 * 745 + 2_000), tool.MAX_DECODE_ROWS)
        self.assertLess(tool.MAX_DECODE_ROWS, tool.MAX_EXPORTED_ROWS)

    def test_select_one_run_and_table(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(tool.subprocess, "run") as run:
            toc = Path(tmp) / "toc.xml"
            toc.write_text(TOC.replace("<run>", '<run number="1"/><run number="3">'))
            with self.assertRaisesRegex(ValueError, "multiple Instruments runs"):
                tool.export(Path("fixture.trace"), Path(tmp))
            path, schema, _ = tool.export(Path("fixture.trace"), Path(tmp), 3)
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


class DecodeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "decode.json"
        self.out.write_text("unchanged")
        self.launch = LAUNCH.replace('pid="123"\n', 'pid="123" return-exit-status="0"\n').replace(
            'qwen4-greedy"', 'qwen4-greedy /model --max-tokens 2 --mtp-depth 0"')
        # Milliseconds. One prefill command and two AR commands. Overlapping
        # intervals in command 42 leave a genuine hole from 16 to 18.
        self.encoders = [(1, 3, 41), (5, 3, 41), (11, 4, 42), (14, 2, 42),
                         (18, 2, 42), (31, 10, 43)]
        self.samples = [(1, 3, "steel_attention_f32 (9)"), (5, 1, "mix (1)"),
                        (10, 2, "cross-start"), (11, 3, "mix (1)"), (12, 3, "mix (2)"),
                        (14, 2, "other"), (15, 4, "cross-gap"), (16, 2, "gap"),
                        (18, 2, "mix (1)"), (25, 1, "between"), (31, 1, "mix (2)"),
                        (40, 2, "cross-end"), (41, 1, "after")]
        self.parents = [{"ph": "X", "pid": 2, "tid": 3, "name": "prefill chunk", "ts": 0, "dur": 7000},
                        {"ph": "X", "pid": 2, "tid": 4, "name": "AR step", "ts": 10000, "dur": 10000},
                        {"ph": "X", "pid": 2, "tid": 4, "name": "AR step", "ts": 30000, "dur": 10000}]

    def export(self, command, check):
        dest = Path(command[command.index("--output") + 1])
        if "--toc" in command:
            dest.write_text(f'<trace-toc><run number="1"/><run number="3">{self.launch}<data>'
                            f'<table schema="{tool.SHADERS}"/><table schema="{tool.ENCODERS}"/>'
                            '</data></run></trace-toc>')
            return
        self.assertIn('run[@number="3"]', command[-1])
        if tool.SHADERS in command[-1]:
            schema, key, rows = tool.SHADERS, "name", self.samples
        else:
            self.assertIn(tool.ENCODERS, command[-1])
            schema, key, rows = tool.ENCODERS, "cmdbuffer-id", self.encoders
        # Reverse export order. The encoder rows have no human-readable label.
        data = "".join(f'<row><start>{t * 10**6}</start><duration>{d * 10**6}</duration>'
                       f'<str>{v}</str><channel>Compute</channel><process fmt="python3 (123)"/></row>'
                       for t, d, v in reversed(rows))
        dest.write_text(fixture(schema, "start duration " + key + " channel-name process", data))

    def convert(self, events=None, *options):
        argv = ["convert", "fixture.trace", "--process", "saragossa", "--run", "3",
                "--window", "decode", "-o", str(self.out), *options]
        if events is not None:
            source = self.root / "run.json"
            source.write_text(json.dumps({"traceEvents": events}))
            argv += ["--merge", str(source)]
        with patch.object(tool.subprocess, "run", side_effect=self.export) as run, \
                patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()) as table:
            tool.main()
            self.assertEqual(run.call_count, 2 if "--encoders" in options else 3)
        merged = json.loads(self.out.read_text())["traceEvents"]
        self.assertEqual(merged[:len(events or [])], events or [])
        return table.getvalue(), [e for e in merged if e["ph"] == "X" and e["pid"] == 3]

    def refused(self, message, events=None):
        with redirect_stderr(io.StringIO()) as error, self.assertRaises(SystemExit) as ex:
            self.convert(events)
        self.assertEqual(ex.exception.code, 1)
        self.assertIn(message, error.getvalue())
        self.assertEqual(self.out.read_text(), "unchanged")

    def test_stock_decode_and_exact_dispatch_totals(self):
        table, spans = self.convert(self.parents, "--encoders", "--expect-steps", "2")
        self.assertIn("encoder ms/step", table)
        self.assertEqual([e["args"]["decode_step"] for e in spans], [0, 0, 0, 1])
        events = dispatch_trace(self.parents)["traceEvents"]
        path = self.root / "results.json"
        path.write_text(json.dumps(abba()))
        for mode in ("--encoders", "--shader-timeline"):
            table, _ = self.convert(events, mode, "--require-mode", "dispatch", "--top", "1",
                                    "--abba", str(path), "--abba-arm", "B", "--abba-len", "4096")
            self.assertIn("0.100000 2 1.00 affine_qmv", " ".join(table.split()))
            self.assertNotIn("mix", table)
            self.assertNotIn("idle", table)
            self.assertIn("0.300000 - 0.150000 = +0.150000", table)

    def test_incomplete_stock_capture_cannot_publish(self):
        for options in [("--expect-steps", "3"), ("--require-mode", "dispatch"), ("--untraced-ms", "1")]:
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.convert(self.parents, "--encoders", *options)
            self.assertEqual(self.out.read_text(), "unchanged")

    def test_chrome_count_and_coverage(self):
        events = self.parents + [dict(self.parents[-1], pid=1), dict(self.parents[-1], cat="GPU section"),
                                 dict(self.parents[-1], cat="GPU untracked")]
        table, spans = self.convert(events, "--shader-timeline", "--top", "1")
        self.assertIn("2 AR steps via trailing buffers after prefill (Chrome)", table)
        self.assertEqual(table.splitlines()[2].split(), ["3.500000", "35.00%", "4", "mix"])
        self.assertNotIn("other", table)
        self.assertIn("Encoder busy 8.500000 ms/step, sampled 4.000000 ms/step", table)
        self.assertIn("inter-dispatch / idle estimate: 4.500000 ms/step (45.00%", table)
        self.assertEqual([(e["name"], e["ts"]) for e in spans],
                         [("mix (1)", 10000), ("mix (2)", 11000), ("other", 13000),
                          ("mix (1)", 17000), ("mix (2)", 30000)])
        self.assertEqual([e["args"]["decode_step"] for e in spans], [0, 0, 0, 0, 1])
        self.assertEqual([e["args"]["cmdbuffer-id"] for e in spans], ["42"] * 4 + ["43"])

    def test_explicit_ids_override_tail(self):
        self.encoders.append((42, 3, 44))
        self.samples.append((42, 2, "cleanup"))
        for event, ident in zip(self.parents[1:], ("0x2a", 43)):
            event["args"] = {"cmdbuffer-id": ident}
        table, spans = self.convert(self.parents)
        self.assertIn("via Chrome cmdbuffer-id", table)
        self.assertEqual(len(spans), 5)
        self.assertNotIn("cleanup", table)

    def test_launch_count_without_chrome_slices(self):
        for events in (None, [{"ph": "i", "pid": 1, "name": "accelerations"}]):
            table, spans = self.convert(events)
            self.assertIn("2 AR steps via trailing buffers after prefill (launch)", table)
            self.assertIn("encoder span proxy, 9.500000 ms/step", table)
            self.assertEqual(spans[0]["ts"], 0)
            self.assertEqual(len(spans), 5)

    def test_conflicting_chrome_evidence_never_falls_back(self):
        a, b, c = self.parents
        self.refused("AR generation", [{"name": "accelerations", "args": {"generation_mode": {"value": "suffix"}}}])
        self.refused("original Chrome", [{"cat": "Metal shader sample"}])
        self.refused("step count", [a, b])
        self.refused("prefill cmdbuffer-id", [dict(a, args={"cmdbuffer-id": 42}), b, c])
        self.refused("serial Chrome", [a, b, dict(c, tid=9)])
        self.refused("serial Chrome", [a, b, dict(c, name="MTP draft")])
        self.refused("common GPU time offset", [a, b, dict(c, ts=35000)])
        b["args"] = {"cmdbuffer-id": 42}
        self.refused("cmdbuffer-id", self.parents)
        for ident in (42, 99, "bad"):
            self.refused("cmdbuffer-id", [a, b, dict(c, args={"cmdbuffer-id": ident})])

    def test_unproven_tail_or_incomplete_capture(self):
        launch = self.launch
        self.launch = LAUNCH
        self.refused("unambiguous AR count")
        self.launch = launch.replace('status="0"', 'status="1"')
        self.refused("Incomplete Instruments launch")
        self.launch = launch.replace("depth 0", "depth 1")
        self.refused("--mtp-depth 0")
        self.launch = launch
        self.samples.pop(0)
        self.refused("No sampled bulk prefill")
        self.samples = [(2, 1, "moe_seg_down_plain")]
        self.refused("No shader samples")
        self.samples.append((31, 1, "gemm_nax_u8"))
        self.refused("Bulk prefill kernel inside")

    def test_refuse_ambiguous_buffers(self):
        for row, message in [((42, 1, 41), "reused"), ((19, 3, 44), "Overlapping"),
                             ((42, 1, ""), "cmdbuffer-id"), ((42, 1, 44), "prefill count")]:
            self.encoders.append(row)
            self.refused(message, self.parents)
            self.encoders.pop()

    def test_refuse_two_processes_or_devices(self):
        samples = [(1, 1, "mix", None, {"pid": "123", "gpu": "A"})]
        for pid, gpu in (("456", "A"), ("123", "B"), ("", "A")):
            encoders = [(0, 3, "compute", None, {"pid": pid, "gpu": gpu, "cmdbuffer-id": "1"})]
            with self.assertRaisesRegex(ValueError, "one PID and GPU"):
                tool.decode_window(samples, encoders, [], None)

    def test_step_with_no_samples_still_counts(self):
        self.samples = [(11, 3, "affine_qmv_fast_u6 (9)"), (14, 2, "affine_qmv_fast_u8 (7)")]
        table, _ = self.convert(self.parents)
        self.assertEqual(table.splitlines()[2].split(), ["2.500000", "25.00%", "2", "affine_qmv"])
        self.assertIn("inter-dispatch / idle estimate: 6.000000 ms/step (60.00%", table)


if __name__ == "__main__":
    unittest.main()
