"""Campaign shapes with invented values and timestamps."""

from argparse import Namespace
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parent))
import perf_history as perf


class HistoryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.defaults = Namespace(model=None, commit=None, date=None)

    def save(self, name, data):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
        return path

    def test_paired_estimate_keeps_its_own_interval_and_arm_revisions(self):
        self.save("2030-01-03-ab/inputs.json", {
            "arms": {"A": {"revision": "aaaa"}, "B": {"revision": "bbbb"}},
            "model": {"directory": "/scratch/toy-model"}})
        path = self.save("2030-01-03-ab/run/result.json", {"cells": {"demo-128": {
            "arms": {"A": {"binary": "A", "stats": {"rate": {"median": 2, "p95": 7}}},
                     "B": {"binary": "B", "stats": {"rate": {"median": 5, "sd": 1}}}},
            "metrics": {"rate": {"ratio_B_A": 2.4, "blocks_B_A": [2, 3], "ci95": [2, 3]}}
        }}})
        rows = perf.collect(path, self.defaults)
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(r["model"] == "toy-model" and r["date"] == "2030-01-03" for r in rows))
        ratio, a, b = rows
        self.assertEqual((ratio["metric"], ratio["estimate"], ratio["ci"]),
                         ("rate.ratio_B_A", 2.4, [2, 3]))
        self.assertIsNone(ratio["median"])
        self.assertEqual([a["commit"], b["commit"]], ["aaaa", "bbbb"])
        self.assertEqual([a["median"], b["median"]], [2, 5])
        self.assertIsNone(b["ci"])

    def test_markdown_and_cells_describe_ranges_and_missing_samples(self):
        self.save("run/freeze.json", {"engines": {"engine": {"commit": "abc"}},
                                     "configs": {"demo": {"engine": "engine", "model_name": "mini"}}})
        analysis = self.save("run/analysis.json", {"cells": [
            {"name": "demo", "length": 64,
             "metrics": {"decode_tok_s": {"median": 3, "low": 1, "high": 4, "n": 2}}},
            {"name": "missing", "length": 64, "metrics": {"decode_tok_s": {"n": 0}}}]})
        table = self.save("run/tables.md", """| Row | Input | Decode tok/s | Failures |
|---|---:|---|---|
| demo (tuned) | 64 | 3 [1–4] (2/3) | — |
| missing | 64 | — (0/3) | 3 |

| Left | Right | Input | Decode |
| demo | base | 64 | 1.2 |
""")
        self.assertEqual(list(perf.inputs([str(self.root)])), [analysis])
        self.defaults.date = "2030-03-01"
        rows = perf.collect(analysis, self.defaults)
        self.assertEqual(rows, perf.collect(table, self.defaults))
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0]["cell"], rows[0]["commit"], rows[0]["range"]),
                         ("demo/64", "abc", [1, 4]))
        self.assertIsNone(rows[0]["ci"])

    def test_intervals_touch_overlap_and_never_cross_series(self):
        points = []
        for day, low, high in [(1, 10, 12), (2, 9, 10), (3, 5, 8), (4, 6, 9)]:
            points.append(dict(date=f"2030-03-0{day}", model="m", cell="x", metric="rate",
                               median=(low + high) / 2, ci=[low, high]))
        points.append(dict(points[-1], model="other", median=1, ci=[0, 2]))
        points.append(dict(points[-1], cell="other", model="m"))
        points.append(dict(points[-1], cell="x", metric="latency"))
        path = self.save("results.json", list(reversed(points)))
        rows = perf.history([path], self.defaults)
        self.assertEqual([r["date"] for r in rows if r["regression"]], ["2030-03-03"])
        html = perf.report(rows)
        self.assertEqual(html.count("<svg "), 2)
        self.assertIn("▼ CI drop", html)
        self.assertNotIn("<script", html)
        for part in html.split("<svg ")[1:]:
            ET.fromstring("<svg " + part.split("</svg>")[0] + "</svg>")

    def test_same_day_is_order_independent_and_requires_all_previous_cis(self):
        def sample(day, ci):
            return dict(date=f"2030-01-0{day}", cell="x", metric="rate", median=3, ci=ci)

        a = self.save("a.json", [sample(1, [9, 11]), sample(2, [9, 11]), sample(4, None)])
        b = self.save("b.json", [sample(2, [2, 4]), sample(3, [2, 4]), sample(4, [9, 11]),
                                 sample(5, [1, 2])])
        rows = perf.history([a, b], self.defaults)
        self.assertEqual(rows, perf.history([b, a], self.defaults))
        self.assertEqual([(r["date"], r["ci"]) for r in rows if r["regression"]],
                         [("2030-01-02", [2, 4])])

    def test_mapping_keys_and_paired_bounds(self):
        shared = {"name": "same", "cell": "same", "metrics": {
            "one": {"ratio_B_A": 2, "median": 99, "ci": [1, 3]},
            "two": {"speedup": 4, "ci_low": 3, "ci_high": 5}}}
        path = self.save("analysis.json", {"cells": {"a": shared, "b": shared}})
        rows = perf.history([path], self.defaults)
        self.assertEqual(len(rows), 4)
        self.assertEqual({r["cell"] for r in rows}, {"a", "b"})
        self.assertTrue(all(r["median"] is None for r in rows))
        self.assertEqual({r["estimate"]: r["ci"] for r in rows}, {2: [1, 3], 4: [3, 5]})

    def test_cli_rejects_all_source_and_output_aliases(self):
        summary = self.save("run/analysis.json", {"metric": "x", "median": 3})
        sources = [summary] + [self.save(p, {}) for p in ("run/freeze.json", "run/session.json", "inputs.json")]
        saved = {path: path.read_bytes() for path in sources}
        html = self.save("report.html", "old")
        args = [sys.executable, "-I", "-B", perf.__file__, str(summary), "--html", str(html), "--jsonl"]
        for index, source in enumerate([*sources, html]):
            alias = self.root / str(index)
            os.link(source, alias)
            for path in (source, alias):
                result = subprocess.run([*args, str(path)], capture_output=True)
                self.assertNotEqual(result.returncode, 0, path)
                self.assertEqual(html.read_text(), "old")
                self.assertEqual({p: p.read_bytes() for p in sources}, saved)

    def test_cli_preserves_outputs_on_limits_overflow_and_render_failure(self):
        report = self.save("history.html", "old html")
        lines = self.save("history.jsonl", "old jsonl")
        cmd = [sys.executable, "-I", "-B", perf.__file__, "--html", str(report), "--jsonl", str(lines)]
        for data in ([{"metric": "r", "median": 3}] * 20001, {"metric": "r", "median": 10**400},
                     [{"metric": "r", "median": n} for n in (-1e308, 1e308)]):
            path = self.save("analysis.json", data)
            result = subprocess.run([*cmd, str(path)], capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertNotIn(b"Traceback", result.stderr)
            self.assertEqual((report.read_text(), lines.read_text()), ("old html", "old jsonl"))
            self.assertEqual(set(self.root.iterdir()), {path, report, lines})

    def test_older_summaries_and_untrusted_labels(self):
        path = self.save("analysis.json", {"cells": {
            "tiny<&>": {"median_ms": {"cold": 2.5}},
            "case": {"median_tok_s": {"A": 1, "B": 2},
                     "B_vs_A": {"decode": {"gain_pct": 5, "ci95_pct": [2, 8]}}}
        }, "model": "<script>", "commit": "a<b"})
        rows = perf.history([path], self.defaults)
        self.assertEqual(len(rows), 4)
        html = perf.report(rows)
        self.assertNotIn("<script>", html)
        self.assertIn("tiny&lt;&amp;&gt;", html)
        self.assertIn("a&lt;b", html)

    def test_cli_glob_reimport_and_no_overwrite_on_empty(self):
        self.save("2030-05-01-a/run/analysis.json", {"cells": [
            {"name": "base", "length": 16, "metrics": {"rate": {"median": 7, "ci": [6, 8]}}}]})
        self.save("2030-05-02-b/run", "unrelated executable")
        history = self.root / "history.jsonl"
        report = self.root / "report.html"
        pattern = str(self.root / "*/run")
        command = [sys.executable, "-I", "-B", perf.__file__, "--html", str(report), "--jsonl"]
        subprocess.run([*command, str(history), pattern, pattern], check=True)
        rows = history.read_text().splitlines()
        self.assertEqual(len(rows), 1)
        self.assertEqual(json.loads(rows[0])["date"], "2030-05-01")
        second = self.root / "second.jsonl"
        subprocess.run([*command, str(second), str(history), pattern], check=True)
        self.assertEqual(history.read_bytes(), second.read_bytes())
        result = subprocess.run([*command, str(history), str(self.root / "*.missing")],
                                capture_output=True, check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(rows, history.read_text().splitlines())


if __name__ == "__main__":
    unittest.main()
