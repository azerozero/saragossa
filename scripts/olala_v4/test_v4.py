"""Synthetic CPU tests. No framework import, checkpoint, inference or download."""

from contextlib import nullcontext, redirect_stdout
import io
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_v4 as build
import common as c
import downstream_v4 as downstream
import export_v4 as export
import judge_v4 as judge
import power_v4 as power
import replay_v4 as replay


def step(ids, offset, cache):
    return np.array([3., 1., -1.]), offset + len(ids)


class Artifacts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dest = self.root / "prompt"
        self.case = dict(prompt=[1, 2, 1, 2], rows=3, stratum="code-greedy", forced=[])
        self.args = (self.dest, self.case, "manifest", 2, 3)

    def test_positions_forced_and_resume(self):
        seen = []

        def observe(ids, offset, cache):
            seen.append((ids, offset, cache))
            return step(ids, offset, cache)

        self.case.update(stratum="code-independent", forced=[2, 1])
        self.assertEqual(export.export_one(*self.args, observe), "exported")
        self.assertEqual(seen, [([1, 2], 0, None), ([1], 2, 2), ([2], 3, 3),
                                ([2], 4, 4), ([1], 5, 5)])
        self.assertEqual(export.export_one(*self.args, None), "verified")
        self.assertEqual((self.dest / "seq.ids").read_bytes(), b"1,2,1,2,2,1")
        self.assertEqual((self.dest / export.TORCH_FILE).read_bytes(),
                         np.array([[3., 1., -1.]] * 3, dtype="<f4").tobytes())

    def test_greedy_frozen_across_controls(self):
        export.export_one(*self.args, step)
        ids, _, meta = export.read_shard(*self.args)
        self.assertEqual(ids, [1, 2, 1, 2, 0, 0])
        self.assertIs(meta["tf32"], False)
        seen = []

        def other(tokens, offset, cache):
            seen.append(tokens)
            return np.array([0., 0., 2.]), 1

        args = (self.root / "bf16", *self.args[1:])
        export.export_one(*args, other, ids)
        self.assertEqual(seen[-2:], [[0], [0]])
        with self.assertRaises(ValueError):
            export.read_shard(*args)

    def test_crash_no_partial_shard(self):
        def crash(ids, offset, cache):
            if offset >= 4:
                raise RuntimeError("interruption")
            return step(ids, offset, cache)

        with self.assertRaises(RuntimeError):
            export.export_one(*self.args, crash)
        self.assertFalse(self.dest.exists())
        export.export_one(*self.args, step)

    def test_corrupted_metadata(self):
        export.export_one(*self.args, step)
        path = self.dest / (export.TORCH_FILE + ".json")
        meta = c.parse(path.read_bytes())
        for key, value in [("ids_sha256", "bad"), ("tf32", 0), ("rows", 2), ("vocab", 4),
                           ("compute_dtype", "bf16"), ("revision", "other"), ("sha256", ""),
                           ("manifest_sha256", "new"), ("prefill_tokens", 4)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                path.write_bytes(c.encoded(dict(meta, **{key: value})))
                export.export_one(*self.args, None)

    def test_bad_logits_even_with_matching_hash(self):
        export.export_one(*self.args, step)
        path = self.dest / export.TORCH_FILE
        side = self.dest / (export.TORCH_FILE + ".json")
        meta = c.parse(side.read_bytes())
        original = path.read_bytes()
        for bad in (original[:-1], original + b"x", np.array([np.nan] * 9, "<f4").tobytes(),
                    np.array([np.inf] * 9, "<f4").tobytes(), np.arange(9, dtype="<f4").tobytes()):
            path.write_bytes(bad)
            side.write_bytes(c.encoded(dict(meta, sha256=c.sha(path))))
            with self.assertRaises(ValueError):
                export.read_shard(*self.args)

    def test_bad_prefix_link_and_unsealed_file(self):
        export.export_one(*self.args, step)
        path = self.dest / "seq.ids"
        path.write_text("0,2,1,2,0,0")
        with self.assertRaises(ValueError):
            export.read_shard(*self.args)
        link = self.root / "link"
        link.symlink_to(path)
        with self.assertRaises(ValueError):
            c.checked(link)
        m = self.root / "m.json"
        c.seal(m, {"n": 2})
        with self.assertRaises(FileExistsError):
            c.seal(m, {"n": 4})
        m.write_text('{"n":3}')
        with self.assertRaises(ValueError):
            c.unseal(m)
        with self.assertRaises(ValueError):
            c.parse('{"rows":2,"rows":3}')


class Statistics(unittest.TestCase):
    def test_stratified_paired_whole_units(self):
        sample = [[1., 10.], [1., 10.], [3., 30.]]
        mean, ub = c.bootstrap(sample, ["a", "a", "b"])
        self.assertEqual(mean, [2., 20.])
        self.assertEqual(mean, ub)
        self.assertEqual(c.DRAWS, 10_000)
        values = [[0., 1.], [1., 0.]]
        self.assertEqual(c.bootstrap(values, ["a", "a"])[1], [1., 1.])

    def test_numerics_and_strict_margin(self):
        t = np.array([[10001., 10000., -10000.], [0., 0., 0.]], dtype="<f4")
        a = np.array([[10000., 10001., -10000.], [0., 0., 1.]], dtype="<f4")
        cal = dict(mean_floor=0, p99_floor=0, margin=1.)
        p = judge.measure(t, dict(E=t, X=a), cal)
        self.assertEqual(p["decisive_rows"], 0)
        self.assertEqual(p["E"]["mean"], 0.)
        self.assertAlmostEqual(p["X"]["mean"],
                               (np.tanh(.5) + np.log((2 + np.e) / 3) - 1 / 3) / 2)
        p = judge.measure(t, dict(E=t, X=a), dict(cal, margin=.99))
        self.assertEqual(p["X"]["flips"], 1)

    def test_all_gates_isolated(self):
        base = dict(stratum="s", E=dict(mean=0., flips=0), X=dict(mean=0., flips=0),
                    decisive_rows=1, mean_pass=True, p99_pass=True)
        self.assertTrue(judge.gates({"p": base})["kl_pass"])
        for gate, change in (
            ("primary", dict(X=dict(mean=.001, flips=0))),
            ("absolute", dict(E=dict(mean=.006, flips=0), X=dict(mean=.006, flips=0))),
            ("mean", dict(mean_pass=False)), ("p99", dict(p99_pass=False)),
            ("decisive", dict(X=dict(mean=0., flips=1))),
        ):
            report = judge.gates({"p": dict(base, **change)})
            self.assertFalse(report["kl_pass"])
            self.assertEqual([k for k, v in report["gates"].items() if not v], [gate])

    def test_floors_and_non_gating_controls(self):
        t = np.zeros((100, 4))
        x = t.copy()
        x[:2, 0] = .2
        p = judge.measure(t, dict(E=t, X=x, fork=x * 1000),
                          dict(mean_floor=.001, p99_floor=.0001, margin=0))
        self.assertTrue(p["mean_pass"])
        self.assertFalse(p["p99_pass"])
        self.assertGreater(p["fork"]["mean"], 1.)
        p["stratum"] = "s"
        self.assertFalse(judge.gates({"p": p})["kl_pass"])

    def test_power_and_impossible_alternatives(self):
        d = power.design(.005, .0002, .002, .001, .05, 0)
        self.assertEqual(d["primary_n"], 242)
        self.assertEqual(d["prompts"], 256)
        self.assertEqual(d["tasks"], 3200)
        self.assertEqual(d["downstream_n"], 3092)
        self.assertEqual(power.design(.005, .0002, .002, .001, .1, 0)["downstream_n"], 6183)
        self.assertGreater(power.design(.001, 0, .002, .0049, .05, 0)["prompts"], 256)
        for sd, expected in ((0, 0), (.1, c.EXCESS), (float("nan"), 0)):
            with self.assertRaises(ValueError):
                power.needed(sd, expected, c.EXCESS)


class Corpus(unittest.TestCase):
    def test_layout(self):
        plan = c.layout(32)
        self.assertEqual(plan[:3], [(255, 128), (256, 128), (257, 128)])
        self.assertEqual(plan.count((2048, 128)), 4)
        self.assertEqual(plan[-1], (32768 - 1023, 1024))
        self.assertEqual(len(plan), 32)
        self.assertEqual(len(c.STRATA), 8)
        self.assertEqual(build.normalized("e\u0301 a"), build.normalized("É   A"))

    def test_disjoint_selection(self):
        class Tokenizer:
            def decode(self, ids, **kwargs):
                return ("é <|im_start|>user <|im_start|>assistant <|im_start|>user <|channel_start|>tools"
                        + str(ids[0]))

        pools = {d: [([10 * i + j] * 500, [str(10 * i + j)]) for j in range(10)]
                 for i, d in enumerate(c.DOMAINS)}
        ids = {(0,) * 255}
        used = {"1"}
        cases = build.select(pools, Tokenizer(), 2, 42, ids, used)
        self.assertEqual(len(cases), 16)
        self.assertTrue(all(case["prompt"][0] not in (0, 1) for case in cases.values()))
        with self.assertRaises(ValueError):
            build.select(pools, Tokenizer(), 3, 42, ids, used)

    def test_paired_grading(self):
        tasks = downstream.make_tasks(40, 35, set())
        old = {c.digest(c.encoded(t["request"])) for t in tasks.values()}
        new = downstream.make_tasks(40, 35, old)
        self.assertTrue(all(c.digest(c.encoded(t["request"])) not in old for t in new.values()))
        results = {}
        for name, t in tasks.items():
            answer = t["answer"]
            if t["kind"] == "tools":
                fn = dict(name=answer["name"], arguments=c.encoded(answer["arguments"]).decode())
                call = dict(type="function", id="call_0", function=fn)
                results[name] = dict(finish="tool_calls", content="", calls=[call])
                for args in ('{}', '{"quantity":true}', '{"item":"x","item":"y"}'):
                    bad = dict(call, function=dict(fn, arguments=args))
                    self.assertFalse(downstream.grade(t, dict(results[name], calls=[bad])))
                self.assertFalse(downstream.grade(t, dict(results[name], calls=[call, call])))
            else:
                choice = dict(finish_reason="stop", message=dict(role="assistant", content=answer,
                                                                reasoning_content="discard"))
                results[name] = downstream.visible(dict(model="olala", choices=[choice]))
                self.assertNotIn("discard", str(results[name]))
                self.assertFalse(downstream.grade(t, dict(results[name], finish="length")))
            self.assertTrue(downstream.grade(t, results[name]))
        passed = downstream.evaluate(tasks, dict(E=results, X=results))
        self.assertEqual(passed["accuracy_E"], 1)
        self.assertTrue(passed["downstream_pass"])
        wrong = {name: dict(result, content="wrong") for name, result in results.items()}
        failed = downstream.evaluate(tasks, dict(E=results, X=wrong))
        self.assertFalse(failed["downstream_pass"])
        self.assertEqual(failed["loss_ub95"], 1.)


class Pipeline(unittest.TestCase):
    """Use the production readers across a complete miniature eight-stratum pilot."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = self.root = Path(tmp.name)
        sources = root / "sources"
        records = [dict(id=str(j), text=str(j), domain=d)
                   for i, d in enumerate(c.DOMAINS) for j in range(10 * i, 10 * i + 8)]
        sources.write_bytes(b"\n".join(map(c.encoded, records)))
        v3 = root / "v3.json"
        v3.write_bytes(c.encoded(dict(cases=[dict(ids=[63], rendered="63")] * 113)))
        tok = root / "tokenizer.json"
        tok.write_bytes(b"synthetic")
        self.enterContext(patch.dict(c.PINS, {"tokenizer.json": c.sha(tok)}))
        self.enterContext(patch.object(build, "V3_SHA", c.sha(v3)))
        for module in (build, c):
            self.enterContext(patch.object(module, "VOCAB", 64))
        self.enterContext(redirect_stdout(io.StringIO()))
        tokenizer = SimpleNamespace(
            encode=lambda text, **kw: SimpleNamespace(ids=[int(text)] * 450),
            decode=lambda ids, **kw: (f"é {ids[0]} <|im_start|>user <|im_start|>assistant "
                                      "<|im_start|>user <|channel_start|>tools"))
        fake = SimpleNamespace(Tokenizer=SimpleNamespace(from_file=lambda _: tokenizer))
        self.enterContext(patch.dict(sys.modules, {"tokenizers": fake}))
        self.args = SimpleNamespace(sources=sources, model=root, out=root / "pilot", seed=1,
                                    pilot_per_stratum=2, pilot_tasks=8, prefill=128, exclude=[],
                                    v3=v3, serve_bin=tok, replay_bin=tok, pilot=None, power=None,
                                    calibration=None)
        with patch.object(build, "preflight"):
            build.freeze(self.args)
        self.m, self.key = c.manifest(self.args.out)

    def test_build_rejects_reuse_and_stale_binary(self):
        with patch.object(build, "preflight"), self.assertRaises(FileExistsError):
            build.freeze(self.args)
        self.args.replay_bin.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "unregistered"):
            replay.replay(SimpleNamespace(corpus=self.args.out, binary=self.args.replay_bin,
                                          arm="X"))

    def test_bad_preflight(self):
        with patch.object(build.subprocess, "run", return_value=SimpleNamespace(stdout="0 passed")):
            with self.assertRaisesRegex(ValueError, "missing Rust lever"):
                build.preflight(self.args.replay_bin)

    def test_pilot_pins_precise_tiling_only_for_x(self):
        switch = "SARAGOSSA_OLALA_FAST_ATTENTION_TILED"
        with patch.dict(os.environ, {switch: "fast"}):
            e, x = c.arm_env("E"), c.arm_env("X")
        self.assertEqual(e["SARAGOSSA_OLALA_FAST"], "weights,reorg")
        self.assertNotIn(switch, e)
        self.assertEqual(x[switch], "precise")
        self.assertEqual(x["SARAGOSSA_OLALA_FAST"],
                         "weights,reorg,linear,attention,geodesic,router,experts,scan,"
                         "grouped_experts,attention_tiled")

    def test_downstream_same_requests_and_no_pilot_promotion(self):
        seen = {"E": [], "X": []}

        def fake_server(binary, model, arm):
            def generate(request):
                self.assertEqual(request["temperature"], 0)
                seen[arm].append(c.encoded(request))
                return dict(content="no answer", calls=[], finish="stop")
            return nullcontext(generate)

        args = SimpleNamespace(corpus=self.args.out, binary=self.args.serve_bin, model=self.root,
                               out=self.root / "answers", kl=None)
        with patch.object(downstream, "verify_model"), patch.object(downstream, "serve", fake_server):
            self.assertTrue(downstream.run(args))
        self.assertEqual(seen["E"], seen["X"])
        self.assertEqual(len(seen["E"]), 8)
        result = c.unseal(args.out / "downstream.json")
        self.assertTrue(result["downstream_pass"])
        self.assertFalse(result["v4_pass"])

    def test_complete_replay_and_corruption(self):
        root, m, key = self.root, self.m, self.key
        truth = root / "T"
        truth.mkdir()
        for name, case in m["prompts"].items():
            export.export_one(truth / name, case, key, m["prefill"], m["vocab"],
                              lambda *args: (np.arange(64), 1))

        def rust(cmd, env, check):
            folder = Path(env["SARAGOSSA_OLALA_DIAG_OUT"])
            name = Path(env["SARAGOSSA_OLALA_DIAG_IDS"]).parent.name
            raw = (truth / name / export.TORCH_FILE).read_bytes()
            (folder / judge.METAL_FILE).write_bytes(raw)
            fast = env["SARAGOSSA_OLALA_FAST"]
            flags = {s: s in fast.split(",") for s in c.ARMS["X"].split(",")}
            flags["attention_tiled"] = env.get("SARAGOSSA_OLALA_FAST_ATTENTION_TILED")
            counter = dict(linear_nax=0, tiled_scan=0, grouped_products=0,
                           tiled_attention_steel=0, tiled_attention_nax=0)
            if flags["attention_tiled"]:
                counter.update(linear_nax=4, tiled_scan=29, grouped_products=72,
                               tiled_attention_nax=7)
            meta = dict(source="saragossa", fast=fast, resolved=dict(flags, reductions=False),
                        state_mode="upstream", quant=0, chunk=256, dispatches=counter,
                        prefill_dispatches=counter, decode_dispatches=dict.fromkeys(counter, 0),
                        rows=128, vocab=64, compute_dtype="f32", sha256=c.digest(raw),
                        ids_sha256=c.sha(truth / name / "seq.ids"),
                        ids_len=len(m["prompts"][name]["prompt"]) + 127)
            (folder / (judge.METAL_FILE + ".json")).write_bytes(c.encoded(meta))

        with patch.object(replay, "verify_model"), patch.object(replay.subprocess, "run", rust):
            for arm in c.ARMS:
                replay.replay(SimpleNamespace(corpus=self.args.out, binary=self.args.replay_bin,
                                              model=root, out=root / arm, arm=arm, truth=truth))
        args = SimpleNamespace(corpus=self.args.out, truth=truth, exact=root / "E",
                               candidate=root / "X", upstream=None, fork=None, report=root / "kl")
        self.assertTrue(judge.judge(args))
        report = c.unseal(args.report)
        self.assertTrue(report["kl_pass"])
        self.assertEqual(len(report["prompts"]), 16)
        self.assertEqual(report["absolute_ub95"], 0.)
        scores = {name: dict(E=True, X=True) for name in m["tasks"]}
        plan = power.pilot_design(report, dict(tasks=scores, split="pilot", manifest_sha256=key),
                                  m, key, SimpleNamespace(min_paired_sd=.005, min_absolute_sd=.002,
                                                          delta=.0002, absolute=.001,
                                                          min_discordance=.05, loss=0))
        self.assertEqual(plan["prompts"], 256)
        side = next((root / "X").glob("*/metal-tf-logits.f32.json"))
        meta = c.parse(side.read_bytes())
        reported = report["prompts"][side.parent.name]["dispatches"]["X"]
        self.assertEqual(reported["tiled_attention_nax"], 7)
        for field, value in (("reductions", True), ("attention_tiled", "fast"),
                             ("attention_tiled", True), ("grouped_experts", False)):
            with self.subTest(field=field, value=value), self.assertRaisesRegex(
                    ValueError, "lever mismatch"):
                resolved = dict(meta["resolved"], **{field: value})
                side.write_bytes(c.encoded(dict(meta, resolved=resolved)))
                judge.judge(args)
        for phase, name, value in (("dispatches", "tiled_attention_nax", -1),
                                   ("prefill_dispatches", "tiled_attention_steel", True),
                                   ("decode_dispatches", "tiled_attention_nax", 1)):
            with self.subTest(phase=phase), self.assertRaisesRegex(ValueError, "invalid counter"):
                counts = dict(meta[phase], **{name: value})
                side.write_bytes(c.encoded(dict(meta, **{phase: counts})))
                judge.judge(args)
        zero = dict.fromkeys(meta["dispatches"], 0)
        side.write_bytes(c.encoded(dict(meta, prefill_dispatches=zero,
                                        decode_dispatches=meta["dispatches"])))
        with self.assertRaisesRegex(ValueError, "tiled attention in decode"):
            judge.judge(args)
        side.write_bytes(c.encoded(dict(meta, dispatches=zero, prefill_dispatches=zero)))
        with self.assertRaisesRegex(ValueError, "tiled attention dispatch mismatch"):
            judge.judge(args)


if __name__ == "__main__":
    unittest.main()
