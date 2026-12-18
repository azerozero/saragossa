"""Synthetic, offline calibration tests. Never load a model or framework."""

from contextlib import redirect_stdout
import importlib.util
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if importlib.util.find_spec("numpy") is None:
    raise unittest.SkipTest("Olala v4 fixtures require NumPy")

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_v4 as build
import calibrate_v4 as cal
import common as c
import judge_v4 as judge


def linear(x, w, bias=None):
    # Sequential f32 reduction, deliberately sensitive to regrouping.
    y = (x * w).cumsum(axis=-1)[..., -1]
    return y if bias is None else y + bias


class Calibration(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(redirect_stdout(io.StringIO()))

    def test_fixed_pair_after_flip_and_third_token_overtake(self):
        t = np.array([4., 7., 6., 0.])
        r = np.array([20., 2., 8., 1.])
        self.assertEqual(cal.observation(t, r, "margin"), 7.)
        self.assertEqual(cal.observation(np.array([2., 2., 2.]), np.arange(3.), "margin"), 1.)
        measured = judge.measure(t[None], {"E": t[None], "X": r[None]},
                                 dict(margin=0, mean_floor=0, p99_floor=0))
        self.assertAlmostEqual(cal.observation(t, r, "floors"), measured["X"]["mean"])
        for bad in (r[:-1], np.full_like(r, np.nan), np.full_like(t, np.inf)):
            with self.assertRaises(ValueError):
                cal.observation(t, bad, "margin")

    def test_prompt_quantiles_and_separate_pooled_gap_quantile(self):
        results = dict(a=dict(subset="floors", values=[0., 10.]),
                       b=dict(subset="floors", values=[1.] * 108),
                       c=dict(subset="margin", values=[100., 500.]),
                       d=dict(subset="margin", values=[0.] * 99))
        prompts = {k: dict(rows=len(v["values"]), subset=v["subset"]) for k, v in results.items()}
        report = cal.estimates(prompts, results)
        self.assertAlmostEqual(report["mean_floor"], 4.96)
        self.assertAlmostEqual(report["p99_floor"], 9.811)
        self.assertAlmostEqual(report["margin"], 460.)
        self.assertEqual(report["margin_rows"], 101)
        for wrong in ([0., 0.], [1.], [1., np.nan], [1., -1.]):
            results["c"]["values"] = wrong
            with self.assertRaises(ValueError):
                cal.estimates(prompts, results)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            cal.estimates(prompts, {})

    def test_linear_bias_and_non_f32_casts_are_preserved(self):
        f = SimpleNamespace(linear=linear)
        x = np.ones(5, np.float32)
        w = np.array([[1e9, 1, -1e9, 1, 0], [1, 2, 3, 4, 5]], np.float32)
        with cal.split_linear(f, np.float32):
            np.testing.assert_array_equal(f.linear(x, w, np.array([1., 2.], np.float32)), [1., 17.])
            np.testing.assert_array_equal(f.linear(x.astype(float), w.astype(float)), [2., 15.])
        self.assertIs(f.linear, linear)

    def test_end_to_end_same_prefix_reset_resume_and_no_refit(self):
        f = SimpleNamespace(linear=linear)
        fake = SimpleNamespace(nn=SimpleNamespace(functional=f), float32=np.float32)
        calls = []

        def step(ids, offset, cache):
            self.assertEqual(cache, offset or None)
            calls.append((ids, offset))
            w = np.array([[1e9, 1., -1e9, 1.], [.5, 0, 0, 0], [-1., 0, 0, 0]], np.float32)
            return f.linear(np.ones(4, np.float32), w), offset + len(ids)

        a = dict(prompt=[1, 0, 2, 1], forced=[], stratum="v3-greedy", rows=3, subset="floors")
        b = dict(a, forced=[1, 2], subset="margin", stratum="code-independent")
        plan = dict(prompts={"a": a, "b": b}, prefill=c.PLAIN_LIMIT, vocab=3)
        args = self.root, self.root, plan, "plan"
        self.enterContext(patch.dict(sys.modules, {"torch": fake}))
        self.enterContext(patch.object(cal, "load_step", return_value=step))
        with patch.object(cal, "estimates", side_effect=InterruptedError), self.assertRaises(InterruptedError):
            cal.run(*args)
        self.assertFalse((self.root / "calibration.json").exists())
        self.assertEqual(calls, 2 * [(a["prompt"], 0), ([0], 4), ([0], 5)] +
                         2 * [(b["prompt"], 0), ([1], 4), ([2], 5)])
        self.assertIs(f.linear, linear)
        with self.assertRaisesRegex(ValueError, "stale"):
            cal.run(*args[:-1], "different")
        with patch.object(cal, "load_step", side_effect=AssertionError):
            cal.run(*args)
        report = c.unseal(self.root / "calibration.json")
        self.assertGreater(report["mean_floor"], 0.)
        self.assertEqual(report["margin"], 1.)
        with self.assertRaisesRegex(ValueError, "already frozen"):
            cal.run(*args)

    def test_selection_rejects_recycled_source_and_prefix_and_exports_exclusions(self):
        root = self.root
        tok = root / "tokenizer.json"
        tok.write_bytes(b"synthetic")
        self.enterContext(patch.dict(c.PINS, {tok.name: c.sha(tok)}))
        v3 = root / "v3.json"
        v3.write_bytes(c.encoded(dict(cases=[
            dict(name=("long_" if i > 100 else "short_") + str(i), ids=[i, 1],
                 rendered=str(i), greedy=[99]) for i in range(113)])))
        self.enterContext(patch.object(build, "V3_SHA", c.sha(v3)))
        self.enterContext(patch.object(cal, "LONG", {"floors": {"code": 6}, "margin": {"code": 5}}))
        tokenizer = SimpleNamespace(encode=lambda text, **kw: SimpleNamespace(ids=[int(text)] * 140),
                                    decode=lambda ids, **kw: "prefix " + str(ids[0]))
        fake = SimpleNamespace(Tokenizer=SimpleNamespace(from_file=lambda _: tokenizer))
        self.enterContext(patch.dict(sys.modules, {"tokenizers": fake}))
        pilot = dict(format="olala-v4", split="pilot", revision=c.REVISION, pins=c.PINS,
                     v3_sha256=build.V3_SHA, vocab=c.VOCAB, tasks={},
                     prompts={"p": dict(prompt=[200, 200], fingerprints=[build.normalized("used")])})
        c.seal(root / "manifest.json", pilot)
        sources = root / "sources.jsonl"
        rows = [dict(id=doc, domain="code", text=str(i))
                for doc, i in [("used", 199), ("alias", 200), ("fresh", 201), ("new", 202)]]
        args = SimpleNamespace(sources=sources, model=root, v3=v3, pilot=[root], out=root / "cal")
        sources.write_bytes(b"\n".join(map(c.encoded, rows[:-1])))
        with self.assertRaisesRegex(ValueError, "no disjoint"):
            cal.prepare(args)
        sources.write_bytes(b"\n".join(map(c.encoded, rows)))
        plan, key = cal.prepare(args)
        self.assertEqual(plan["torch_prefill"], c.torch_prefill())
        self.assertNotIn("tail_chunk", plan)
        self.assertEqual(cal.prepare(args)[1], key)
        self.assertEqual(c.unseal(args.out / "manifest.json"), plan)
        long = [p for p in plan["prompts"].values() if p["forced"]]
        self.assertEqual({p["prompt"][0] for p in long}, {201, 202})
        self.assertEqual({p["subset"] for p in long}, {"floors", "margin"})
        self.assertTrue(all(len(p["forced"]) == 127 for p in long))
        self.assertTrue(all(p["subset"] == "floors" for p in plan["prompts"].values()
                            if 100 < p["prompt"][0] < 113))
        _, used, _ = build.exclusions(v3, [plan], tokenizer)
        self.assertTrue({build.normalized("fresh"), build.normalized("new")} <= used)
        path = args.out / "calibration.json"
        sha = c.seal(path, dict(manifest_sha256=key, mean_floor=.1, p99_floor=.2, margin=.3))
        frozen, selected = build.read_calibration(path, pilot)
        self.assertEqual((frozen["sha256"], selected), (sha, key))
        with patch.object(c, "QUERY_BLOCK", 1), self.assertRaisesRegex(ValueError, "prefill"):
            build.read_calibration(path, pilot)
        with self.assertRaisesRegex(ValueError, "reuses calibration"):
            build.read_calibration(path, dict(prompts={"reused": long[0]}))
        path.write_bytes(path.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "changed artifact"):
            build.read_calibration(path, pilot)
        sources.write_bytes(sources.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "plan changed"):
            cal.prepare(args)


if __name__ == "__main__":
    unittest.main()
