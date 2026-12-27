"""CPU-only comparison of synthetic Chrome traces, including merged intervals."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import perfetto_compare as tool

LEVER = "SARAGOSSA_QWEN4_MOE_DECODE"


def trace(on, count=3, mode="stage_boundary"):
    events = [dict(ph="i", name="accelerations", pid=1, tid=0, ts=0,
                   args={"device": "synthetic", LEVER: {"value": on, "source": "env"}, "model": "q4", "prompt_hash": "x"})]
    for i in range(count):
        ts = (123 if on else 0) + i * (2500 if on else 3500)
        host = 1_000_000 + ts
        for lane, dur in (("encode", 100), ("submit", 10), ("wait", 300 if on else 500)):
            events.append(dict(ph="X", pid=1, tid=lane, cat=lane, name="AR step", ts=host, dur=dur))
            host += dur
        events.append(dict(ph="X", pid=2, tid=1, name="AR step", cat="AR step", ts=ts, dur=2000))
        totals, kernels = {}, []
        for name, layer, offset, dur, launches in (
                ("MoE", 0, 0, 1200 if not on else (1000 if not i else 300 * i), 3 if on else 7),
                ("HC", 0, 1250, 250 if on else 200, 1),
                ("HC", 1, 1500, 100, 1), ("HC", 0, 1700, 100, 1)):
            events.append(dict(ph="X", pid=2, tid=1, name=name, cat="GPU section", ts=ts+offset,
                               dur=dur, args=dict(layer=layer, launches=launches, sampling_mode=mode)))
            if name == "MoE":
                events[-1]["args"]["moe"] = "fused3" if on else "legacy7"
            total = totals.setdefault(name, dict(ms=0., launches=0))
            total["ms"] += dur / 1000
            total["launches"] += launches
            for j in range(launches):
                first = name == "MoE" and j == 0
                kernels.append(dict(ph="X", name="gemv" if first else "other", pid=3, tid=1,
                                    ts=ts+offset+(50 if first else j), dur=100 if first else 1, cat="Metal"))
        events.extend(kernels)
        events.append(dict(ph="i", name="GPU section totals", cat="AR step", pid=2, tid=1, ts=ts,
                           args=dict(sampling_mode=mode, truncated=False, expected=4, emitted=4,
                                     invalid=0, clipped=0, totals=totals)))
    return {"traceEvents": events}


class CompareTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.a, self.b, self.out = [Path(tmp.name) / f"{n}.json" for n in ("A", "B", "out")]

    def compare(self, b, *args, error=None, a=None):
        self.a.write_text(json.dumps(a or trace(False)))
        self.b.write_text(json.dumps(b))
        argv = ["compare", str(self.a), str(self.b), "--skip", "1", *args]
        with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()) as table, \
                redirect_stderr(io.StringIO()) as err:
            if error:
                with self.assertRaises(SystemExit) as failure:
                    tool.main()
                self.assertNotEqual(failure.exception.code, 0)
                self.assertIn(error, err.getvalue())
            else:
                tool.main()
        return table.getvalue()

    def test_savings_and_alignment(self):
        table = self.compare(trace(True), "--lever", LEVER, "--label-a", "off", "--out", str(self.out))
        self.assertTrue(table.startswith("switch diff"))
        self.assertIn(LEVER, table)
        self.assertIn("B.json  sampling_mode=stage_boundary  steps=2", table)
        self.assertIn("cargo xtask abba", table)
        lines = [" ".join(row.split()) for row in table.splitlines()]
        self.assertIn("MoE [L0] 1.200000 0.450000 +0.750000 7.00 3.00 107.1%", lines)
        self.assertIn("HC [L0] 0.300000 0.350000 -0.050000 2.00 2.00 -7.1%", lines)
        self.assertLess(table.index("MoE [L0]"), table.index("HC [L1]"))
        self.assertLess(table.index("HC [L1]"), table.index("HC [L0]"))
        self.assertIn("host total 0.610000 0.410000 +0.200000", lines)
        self.assertIn("MoE [L0] / gemv 0.100000 0.100000 +0.000000 1.00 1.00 0.0%", lines)
        events = json.loads(self.out.read_text())["traceEvents"]
        self.assertEqual([e["args"]["name"] for e in events if e["name"] == "process_name"][:2],
                         ["off", "B.json"])
        for pid in (1, 2):
            starts = [e["ts"] for e in events if e["pid"] == pid and e.get("cat") == "AR step" and e["ph"] == "X"]
            self.assertEqual(starts, [0, 2001])
            self.assertEqual([e["ts"] for e in events if e["pid"] == pid and e["name"] == "gemv"],
                             [50, 2051])
        counters = [e for e in events if e["ph"] == "C" and e["name"] == "MoE [L0]"]
        self.assertEqual([e["ts"] for e in counters], [0, 2001])
        for e, ms in zip(counters, (0.9, 0.6)):
            self.assertAlmostEqual(e["args"]["ms"], ms)

    def test_refusals(self):
        for b, error in ((trace(True, mode="dispatch_boundary"), "sampling mode"),
                         (trace(True, count=2), "step count")):
            self.compare(b, "--allow-extra-diff", error=error)
        for key in ("model", "prompt_hash"):
            b = trace(True)
            b["traceEvents"][0]["args"][key] = "changed"
            self.compare(b, "--allow-extra-diff", error="model/prompt")
        b = trace(True)
        self.compare(b, error="undeclared switch diff")
        b["traceEvents"][0]["args"]["SARAGOSSA_OPS_SCAN"] = {"value": False, "source": "env"}
        self.compare(b, "--lever", LEVER, error="SARAGOSSA_OPS_SCAN")
        self.compare(b, "--lever", LEVER, "--allow-extra-diff")
        self.compare(b, "--lever", LEVER, "--lever", "SARAGOSSA_OPS_SCAN")
        self.compare(b, "--out", str(self.a), error="overwrite input")
        self.compare(b, "--skip", "-1", error="nonnegative")

    def test_declined_lever_and_one_sided_kernels(self):
        a, b = trace(False), trace(True)
        for doc, requested in ((a, False), (b, True)):
            doc["traceEvents"][0]["args"][LEVER] = {
                "value": False, "source": "declined build", "requested": requested}
        b["traceEvents"] = [e for e in b["traceEvents"] if e.get("cat") != "Metal"]
        table = self.compare(b, "--lever", LEVER, a=a)
        self.assertIn("no verified effective change", table)
        self.assertIn("A only", table)
        self.assertIn("MoE [L0] / gemv", table)

    def test_incomplete_buffers_and_buffer_metadata(self):
        for field in ("outside_buffer", "truncated"):
            b = trace(True)
            b["traceEvents"][-1]["args"][field] = 1
            self.compare(b, "--lever", LEVER, error="clipped")
        b = trace(True)
        next(e for e in b["traceEvents"] if e.get("pid") == 2)["args"] = {"prompt_sha256": "mismatch"}
        self.compare(b, "--lever", LEVER, error="model/prompt")
        b = trace(True)
        b["traceEvents"].pop()
        self.compare(b, "--lever", LEVER, error="empty")

    def test_incomplete_measurements(self):
        for key in ("invalid", "clipped", "dropped", "expected", "emitted"):
            b = trace(False)
            b["traceEvents"][-1]["args"][key] = 1
            self.compare(b, error="incomplete")
        for key in ("ms", "launches"):
            b = trace(False)
            b["traceEvents"][-1]["args"]["totals"]["HC"][key] += 1
            self.compare(b, error="incomplete")
        for mutation in ("duplicate", "missing", "extra"):
            b = trace(False)
            events = b["traceEvents"]
            if mutation == "duplicate":
                events.append(events[-1])
            elif mutation == "missing":
                events.remove([e for e in events if e["name"] == "MoE"][1])
            else:
                events.append(dict(ph="X", name="MTP verify", pid=2, tid=2, ts=12000, dur=100))
            self.assertNotIn("saving =", self.compare(b, error="incomplete"))

    def test_kernel_coverage_after_skip(self):
        for partial in (True, False):
            b = trace(False)
            for e in reversed(b["traceEvents"]):
                if e.get("cat") == "Metal":
                    e["ts"] = 1
                    if partial:
                        break
            report = self.compare(b)
            self.assertIn("Metal deltas unavailable", report)
            self.assertNotIn("gemv 0.100000 0.000000", " ".join(report.split()))

    def test_stage_overlap_preserves_complete_totals_and_checks_kernel_ambiguity(self):
        # The second HC starts slightly before the first ends. The same
        # overlap would be invalid between barriered dispatch samples.
        for mode in ("stage_boundary", "dispatch_boundary"):
            b = trace(False, mode=mode)
            events = b["traceEvents"]
            hc = [e for e in events if e["name"] == "HC"][-2]
            hc["ts"] -= 50.333
            if mode == "dispatch_boundary":
                self.compare(b, a=trace(False, mode=mode), error="incomplete")
                continue
            report = self.compare(b)
            self.assertIn("Stage intervals overlap", report)
            self.assertNotIn("Metal deltas unavailable", report)
            kernel = next(e for e in events if e.get("cat") == "Metal" and e["ts"] > hc["ts"])
            kernel["ts"] = hc["ts"]
            self.assertIn("Metal deltas unavailable", self.compare(b))
            events[-1]["args"]["invalid"] = 1
            self.compare(b, error="incomplete")

    def test_metadata_conflicts_and_observed_paths(self):
        b = trace(True)
        self.assertIn("path MoE [L0] moe: ['legacy7'] -> ['fused3']", self.compare(b, "--lever", LEVER))
        b["traceEvents"][0]["args"]["device"] = "another"
        self.compare(b, "--allow-extra-diff", error="device")
        b = trace(False)
        b.update(model="wrong", metadata={"model": "q4"})
        self.compare(b, error="conflicting")
        for name in ("model", "prompt"):
            b = trace(False)
            b[name] = "q4"
            b["traceEvents"].append(dict(name=name, ph="M", args={"value": "different"}))
            self.compare(b, error="conflicting")

    def test_unmatched_layer_refused_and_folded_shared_cost_reunited(self):
        b = trace(False)
        next(e for e in reversed(b["traceEvents"]) if e["name"] == "HC")["args"]["layer"] = 9
        self.compare(b, error="section coverage")
        a = trace(False)
        for e in a["traceEvents"]:
            if e["name"] == "MoE":
                e.update(dur=1000)
                e["args"]["launches"] = 6
                a["traceEvents"].append(dict(e, name="shared expert", ts=e["ts"]+1000, dur=200,
                                               args=dict(e["args"], launches=1)))
            if e["name"] == "GPU section totals":
                e["args"].update(expected=5, emitted=5)
                e["args"]["totals"].update({"MoE": dict(ms=1., launches=6),
                                             "shared expert": dict(ms=.2, launches=1)})
        report = self.compare(trace(True), "--lever", LEVER, a=a)
        self.assertIn("MoE [L0] includes shared expert on both sides", report)
        self.assertIn("MoE [L0] 1.200000 0.450000 +0.750000", " ".join(report.split()))

    def test_conflicting_named_hash_or_alternate_field(self):
        for name, args in (("prompt_hash", {"value": "different"}),
                           ("model", {"model": "q4", "value": "contradiction"})):
            b = trace(False)
            b["traceEvents"].append(dict(name=name, ph="M", args=args))
            self.compare(b, error="conflicting")
        self.compare(trace(False, mode="unknown"), error="sampling mode")

    def test_old_traces_and_zero_delta(self):
        a = trace(False)
        a["traceEvents"] = [e for e in a["traceEvents"]
                            if e["name"] != "accelerations" and e.get("cat") not in ("submit", "Metal")]
        table = self.compare(a, a=a)
        self.assertIn("missing accelerations metadata", table)
        self.assertIn("n/a", table)
        self.assertNotIn("gemv", table)


if __name__ == "__main__":
    unittest.main()
