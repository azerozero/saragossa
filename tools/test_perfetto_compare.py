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


def dispatch_trace(parents=None):
    if parents is None:
        parents = [dict(ph="X", pid=2, tid=1, name="AR step", ts=3000*i, dur=2000) for i in range(3)]
    events = list(parents)
    for parent in parents:
        if parent["name"] != "AR step":
            continue
        ts = parent["ts"]
        info = dict(sampling_mode="dispatch", section_index=0, layer=0, launches=2)
        events.append(dict(parent, name="HC", cat="GPU section", args=info, dur=250))
        for index, (name, offset, duration) in enumerate([("affine_qmv_4", 0, 100), ("mix", 200, 50)]):
            args = dict(info, section="HC", dispatch_index=index, launches=1)
            events.append(dict(parent, name=name, cat="GPU dispatch", ts=ts+offset, dur=duration, args=args))
        row = dict(sum_ms=.25, union_ms=.25, exclusive_ms=.25, launches=2)
        events.append(dict(ph="i", name="GPU section totals", cat="AR step", ts=ts,
                           pid=2, tid=parent["tid"], args=dict(sampling_mode="dispatch", sections=1,
                           truncated=False, expected=2, emitted=2, invalid=0, clipped=0, all=row, totals={"HC":row})))
    return {"traceEvents": events}


def abba():
    takes = [dict(position=dict(arm=arm, warm=warm), dispatch=dict(decode_ns=1000000,
                  decode_tokens=7 if warm else 128)) for arm in "AB" for warm in (True, False)]
    return dict(status="passed", options=dict(tests=["probe::qwen4_decode_ar_abba"]),
                cells={"4096":dict(takes=takes)}, summary={"4096":{
                    "a":dict(median_ns=25600000), "b":dict(median_ns=38400000)}})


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

    def test_exact_dispatch_counts_skip_and_signed_residual(self):
        a, b = dispatch_trace(), dispatch_trace()
        b["traceEvents"][4]["name"] = "warmup_only"
        table = self.compare(b, "--untraced-ms", ".2", "--untraced-ms", ".125",
                             "--out", str(self.out), a=a)
        self.assertIn("0.100000 2 1.00 0.100000 2 1.00 +0.000000 affine_qmv", " ".join(table.split()))
        self.assertIn("0.150000 ms/step, 4 dispatches (2.00/step)", table)
        self.assertIn("Section envelopes include inter-encoder gaps", table)
        self.assertIn("GPU section total (envelopes) 0.250000 0.250000", " ".join(table.split()))
        self.assertIn("= +0.050000 ms/step", table)
        self.assertIn("= -0.025000 ms/step", table)
        for word in ("GPU untracked", "warmup_only", "approximate"):
            self.assertNotIn(word, table)
        merged = json.loads(self.out.read_text())["traceEvents"]
        self.assertEqual(sum(e.get("cat") == "GPU dispatch" for e in merged), 8)
        self.assertTrue(any(e["ph"] == "C" and e["name"] == "GPU section total (envelopes)"
                            for e in merged))

    def test_dispatch_requires_complete_identity_even_before_skip(self):
        for field, value in [("section", "other"), ("layer", 9), ("dispatch_index", 1),
                             ("section_index", 1), ("launches", 2)]:
            b = dispatch_trace()
            b["traceEvents"][4]["args"][field] = value
            self.compare(b, a=dispatch_trace(), error="incomplete")
        b = dispatch_trace()
        del b["traceEvents"][4]
        self.compare(b, a=dispatch_trace(), error="incomplete")
        self.compare(trace(True), "--lever", LEVER, "--untraced-ms", "1", error="requires a complete")
        self.compare(dispatch_trace(), "--untraced-ms", "nan", a=dispatch_trace(), error="finite")

    def test_abba_request_median_divided_by_scored_tokens(self):
        doc = abba()
        self.out.write_text(json.dumps(doc))
        table = self.compare(dispatch_trace(), "--abba", str(self.out), a=dispatch_trace())
        self.assertIn("0.200000 - 0.150000 = +0.050000", table)
        self.assertIn("0.300000 - 0.150000 = +0.150000", table)
        doc["cells"]["8192"] = {}
        self.out.write_text(json.dumps(doc))
        self.compare(dispatch_trace(), "--abba", str(self.out), a=dispatch_trace(), error="--abba-len")
        doc["options"]["tests"] = ["qwen4_decode_mtp1_abba"]
        self.out.write_text(json.dumps(doc))
        self.compare(dispatch_trace(), "--abba", str(self.out), a=dispatch_trace(), error="AR decode")

    def test_savings_and_alignment(self):
        table = self.compare(trace(True), "--lever", LEVER, "--label-a", "off", "--out", str(self.out))
        self.assertTrue(table.startswith("switch diff"))
        self.assertIn(LEVER, table)
        self.assertIn("B.json  sampling_mode=stage_boundary  steps=2", table)
        self.assertNotIn("envelopes", table)
        self.assertIn("cargo xtask abba", table)
        lines = [" ".join(row.split()) for row in table.splitlines()]
        self.assertIn("MoE [L0] 1.200000 0.450000 +0.750000 1.200000 0.450000 +0.750000 1.200000 0.450000 7.00 3.00", lines)
        self.assertIn("HC [L0] 0.300000 0.350000 -0.050000 0.300000 0.350000 -0.050000 0.300000 0.350000 2.00 2.00", lines)
        self.assertLess(table.index("MoE [L0]"), table.index("HC [L1]"))
        self.assertLess(table.index("HC [L1]"), table.index("HC [L0]"))
        self.assertIn("host total 0.610000 0.410000 +0.200000", lines)
        self.assertIn("MoE [L0] / gemv 0.100000 0.100000 +0.000000 0.100000 0.100000 +0.000000 0.100000 0.100000 1.00 1.00", lines)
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
            self.assertAlmostEqual(e["args"]["union_ms"], ms)
            self.assertAlmostEqual(e["args"]["exclusive_ms"], ms)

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
        for key in ("invalid", "clipped", "dropped", "unresolved", "expected", "emitted"):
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
        # The second HC starts a few ticks before the first ends.
        for mode in ("stage_boundary", "dispatch_boundary"):
            b = trace(False, mode=mode)
            events = b["traceEvents"]
            hc = [e for e in events if e["name"] == "HC"][-2]
            hc["ts"] -= 50.333
            a = trace(False, mode=mode)
            report = self.compare(b, a=a)
            self.assertIn("HC 0.400000 0.399833 +0.000167", " ".join(report.split()))
            self.assertNotIn("10%", report)
            self.assertNotIn("Metal deltas unavailable", report)
            kernel = next(e for e in events if e.get("cat") == "Metal" and e["ts"] > hc["ts"])
            kernel["ts"] = hc["ts"]
            self.assertIn("Metal deltas unavailable", self.compare(b, a=a))
            events[-1]["args"]["invalid"] = 1
            self.compare(b, a=a, error="incomplete")

    def test_routed_shared_overlap_is_merged_before_savings(self):
        def fixture(fused):
            events = []
            def times(union, exclusive, summed, launches):
                return dict(union_ms=union/1000, exclusive_ms=exclusive/1000,
                            sum_ms=summed/1000, launches=launches)
            for ts in (0, 1000, 2000):
                def emit(name, cat, offset, dur, **args):
                    events.append(dict(ph="X", pid=2, tid=1, name=name, cat=cat,
                                       ts=ts+offset, dur=dur, args=args))
                emit("AR step", "AR step", 0, 600)
                mode = "stage_boundary"
                def section(name, offset, dur, launches, **args):
                    emit(name, "GPU section", offset, dur, layer=15, sampling_mode=mode,
                         launches=launches, **args)
                if fused:
                    section("MoE", 0, 59, 3, moe="fused3")
                    emit("untracked", "GPU untracked", 59, 527, cause="between sampled compute encoders")
                    section("HC", 586, 10, 1)
                    totals = {"MoE": times(59, 59, 59, 3), "HC": times(10, 10, 10, 1)}
                    total, count = times(69, 69, 69, 4), 2
                else:
                    # Starts at 129.46 and 129.92 us relative to the original
                    # command. The first HC overlaps the combine by 0.25 us.
                    section("MoE", 0, 40, 3, moe="legacy7")
                    section("shared expert", .46, 37, 1, moe="legacy7")
                    section("shared expert", 37.46, 7, 1, moe="legacy7")
                    section("MoE", 40, 15, 1, moe="legacy7")
                    section("MoE", 55, 5, 1, moe="legacy7")
                    section("HC", 59.75, 10, 1)
                    totals = {"MoE": times(60, 15.75, 60, 5), "shared expert": times(44, 0, 44, 2),
                              "HC": times(10, 9.75, 10, 1)}
                    total, count = times(69.75, 25.5, 114, 8), 6
                events.append(dict(ph="i", name=tool.SUMMARY, cat="AR step", pid=2, tid=1, ts=ts,
                                   args=dict(sampling_mode=mode, truncated=False, expected=count,
                                             emitted=count, invalid=0, clipped=0, totals=totals,
                                             all=total, untracked_ms=.6-total["union_ms"])))
            return {"traceEvents": events}
        a, b = fixture(False), fixture(True)
        report = self.compare(b, "--out", str(self.out), a=a)
        self.assertIn("warning: A sum exceeds union by more than 10%", report)
        self.assertNotIn("warning: B", report)
        rows = [" ".join(line.split()) for line in report.splitlines()]
        self.assertIn("MoE [L15] 0.060000 0.059000 +0.001000 0.059750 0.059000 +0.000750 "
                      "0.104000 0.059000 7.00 3.00", rows)
        self.assertIn("GPU section total 0.069750 0.069000 +0.000750 0.069500 0.069000 +0.000500 "
                      "0.114000 0.069000 8.00 4.00", rows)
        self.assertIn("GPU untracked 0.530250 0.531000 -0.000750", rows)
        events = json.loads(self.out.read_text())["traceEvents"]
        self.assertEqual(len([e for e in events if e["name"] == "untracked"]), 2)
        counters = [e["args"] for e in events if e["name"] == "kind / MoE"]
        self.assertEqual(len(counters), 2)
        for counter in counters:
            self.assertAlmostEqual(counter["union_ms"], .001)
            self.assertAlmostEqual(counter["exclusive_ms"], .00075)
        for key in ("union_ms", "exclusive_ms", "sum_ms"):
            broken = fixture(False)
            broken["traceEvents"][-1]["args"]["totals"]["MoE"][key] += .001
            self.compare(b, a=broken, error="incomplete")

    def test_nested_and_touching_intervals(self):
        intervals = [(dict(ts=t, dur=d), name, 1) for name, t, d in (
            ("MoE", 2, 4), ("MoE", 0, 10), ("MoE", 10, 2),
            ("HC", 5, 3), ("shared expert", 5, 2))]
        rows, total = tool.measure(intervals)
        self.assertEqual(rows["MoE"], tool.Times(12, 9, 16, 3))
        self.assertEqual(rows["HC"], tool.Times(3, 0, 3, 1))
        self.assertEqual(total, tool.Times(12, 9, 21, 5))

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
