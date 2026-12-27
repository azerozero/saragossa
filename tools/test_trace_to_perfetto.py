"""Synthetic Flash-Next logs. No GPU, private tokens or campaign files."""

from contextlib import redirect_stderr
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from trace_to_perfetto import Trace


class TraceTests(unittest.TestCase):
    def convert(self, *lines):
        trace = Trace()
        trace.read(lines)
        events = json.loads(json.dumps(trace.result(), allow_nan=False))["traceEvents"]
        tracks = {(e["pid"], e["tid"]): e["args"]["name"] for e in events if e["ph"] == "M"}
        spans = [e for e in events if e["ph"] == "X"]
        ends = {}
        for span in spans:
            key = span["pid"], span["tid"]
            self.assertIn(span["args"]["clock"], tracks[key])
            self.assertGreater(span["dur"], 0)
            self.assertGreaterEqual(span["ts"], ends.get(key, 0))
            ends[key] = span["ts"] + span["dur"]
        return spans

    def test_duration_only_and_invalid_counter_steps(self):
        record = {"host_ns": {"first_step": 4000, "decode_encode": 1200, "decode_wait": 700},
                  "counts": {"decode_gpu_ns": 2000, "device_bytes": 100}, "chunks": [3],
                  "gpu": [{"pairs": 3, "invalid": 1, "span_ns": None, "union_ns": None},
                          {"pairs": 2, "invalid": 0, "span_ns": 2900, "union_ns": 1400}]}
        result = "FR_RESULT " + json.dumps({"record": record, "tokens": [123456]})
        spans = self.convert("qwen4_prefill_profile mode=ar chunks=1 trunk_gpu_ms=0.25 wall_ms=0.4",
                             result, result)
        self.assertEqual(len(spans), 14)
        self.assertTrue(all(e["args"]["synthetic"] for e in spans))
        self.assertNotIn("123456", json.dumps(spans))
        self.assertEqual(spans[0]["dur"], 250)
        self.assertEqual([e["ts"] for e in spans if e["name"].endswith("first_step")], [0, 4])
        self.assertEqual([e["dur"] for e in spans if e["name"].endswith("union_ns")], [1.4] * 2)

    def test_unsorted_overlapping_dumps_and_independent_clocks(self):
        spans = self.convert(
            'FR_INTERVALS {"clock":"GPU counter ns","stage":"draft","intervals":[[5000,9000],[2000,6000],[0,9000],[8,3]]}',
            'interval stage=verify clock=host start_ns=80000000000000000 end_ns=80000000000000001',
            'FR_RESULT {"record":{"intervals":[{"stage":"decode","begin_ns":7000,"end_ns":8100}]}}')
        self.assertEqual([e["ts"] for e in spans], [0, 3, 5, 0])
        self.assertNotEqual(spans[0]["tid"], spans[1]["tid"])
        self.assertEqual(spans[-1]["dur"], 0.001)

    def test_raw_interval_dump_and_prefixed_profile(self):
        spans = self.convert(
            '[time] qwen4_prefill_profile mode=mtp chunks=2 seed_gpu_ms=0.005',
            '{"intervals":[[1000,2500],[4500,4900]],"clock":"board","stage":"copy"}',
            '{"gpu_start_ns":9223372036854775800,"gpu_end_ns":9223372036854775801}')
        self.assertEqual([e["dur"] for e in spans], [5, 1.5, 0.4, 0.001])
        self.assertEqual(spans[-1]["args"]["clock"], "Metal GPUStartTime")

    def test_mixed_and_contradictory_clocks_are_rejected(self):
        spans = self.convert(
            'FR_INTERVAL {"clock":"host","start_ns":100,"gpu_end_ns":900100}',
            'FR_INTERVAL {"gpu_start_ns":1,"end_ns":2}',
            'FR_INTERVAL {"clock":"host","gpu_start_ns":1,"gpu_end_ns":2}',
            'FR_INTERVAL {"begin_ns":1,"start_ns":1,"end_ns":2}',
            'FR_INTERVALS {"clock":"host","start_ns":1,"intervals":[{"end_ns":2}]}',
            'FR_INTERVALS {"clock":"host","intervals":[{"clock":"GPU counter ns","start_ns":1,"end_ns":2}]}',
            'FR_RESULT {"record":{"clock":"host","stage":"copy","intervals":[[1000,2000],[3000,4000]]}}',
            'FR_INTERVAL {"stage":"gpu","start_ns":5000,"end_ns":6000}')
        self.assertEqual([(e["name"], e["args"]["clock"], e["ts"]) for e in spans],
                         [("copy", "host", 0), ("copy", "host", 2), ("gpu", "GPU counter ns", 0)])

    def test_generated_lane_and_literal_suffix_stay_separate(self):
        spans = self.convert('FR_INTERVALS {"stage":"a","intervals":[[100,500],[200,600]]}',
                             'FR_INTERVAL {"stage":"a #2","begin_ns":300,"end_ns":700}')
        self.assertEqual(len({s["tid"] for s in spans}), 3)

    def test_prose_is_quiet(self):
        with redirect_stderr(io.StringIO()) as errors:
            self.assertEqual(self.convert("Interval [unavailable]", "averaging interval [0, 1)"), [])
        self.assertEqual(errors.getvalue(), "")

    def test_cli_streams_and_refuses_alias_and_span_overflow(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "in.log"
            output = Path(folder) / "trace.json"
            line = 'FR_RESULT {"record":{"host_ns":{"step":1400}}}\n'
            source.write_text(line)
            os.link(source, output)
            cmd = [sys.executable, "-I", "-B", str(Path(__file__).with_name("trace_to_perfetto.py")),
                   str(source), "-o", str(output)]
            self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
            self.assertEqual(source.read_text(), line)
            output.unlink()
            source.write_text(line + 'FR_INTERVAL {"begin_ns":1,"end_ns":2}\n')
            subprocess.run(cmd, check=True)
            saved = output.read_bytes()
            self.assertEqual(len(json.loads(saved)["traceEvents"]), 4)
            source.write_text('FR_INTERVALS {"intervals":[' + ','.join(["[1,2]"] * 100001) + ']}')
            result = subprocess.run(cmd, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(b"spans", result.stderr)
            self.assertEqual(output.read_bytes(), saved)
            self.assertEqual(set(Path(folder).iterdir()), {source, output})

    def test_no_profiling(self):
        self.assertEqual(self.convert("normal request", 'FR_LOAD {"record":{"host_ns":{}}}'), [])


if __name__ == "__main__":
    unittest.main()
