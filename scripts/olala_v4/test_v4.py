"""Synthetic CPU tests. No framework import, checkpoint, inference or download."""

from contextlib import nullcontext, redirect_stdout
import importlib.util
import io
import os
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
import common as c
import downstream_v4 as downstream
import export_v4 as export
import judge_v4 as judge
import long_dev_v4 as long_dev
import power_v4 as power
import probe_tail
import replay_v4 as replay
import sequential_v4 as seq


def step(ids, offset, cache):
    return np.array([3., 1., -1.]), offset + len(ids)


class Artifacts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dest = self.root / "prompt"
        self.case = dict(prompt=[1, 2, 1, 2], rows=3, stratum="code-greedy", forced=[])
        self.args = (self.dest, self.case, "manifest", c.PLAIN_LIMIT, 3)

    def test_positions_forced_and_resume(self):
        seen = []

        def observe(ids, offset, cache):
            seen.append((ids, offset, cache))
            return step(ids, offset, cache)

        self.case.update(stratum="code-independent", forced=[2, 1])
        self.assertEqual(export.export_one(*self.args, observe), "exported")
        self.assertEqual(seen, [([1, 2, 1, 2], 0, None), ([2], 4, 4), ([1], 5, 5)])
        self.assertEqual(export.export_one(*self.args, None), "verified")
        self.assertEqual((self.dest / "seq.ids").read_bytes(), b"1,2,1,2,2,1")
        self.assertEqual((self.dest / export.TORCH_FILE).read_bytes(),
                         np.array([[3., 1., -1.]] * 3, dtype="<f4").tobytes())

    def test_full_prefill_cache_and_scored_rows(self):
        for n in (4095, 4096, 4097, 8192, 31745, 32766):
            prompt = [0] * n
            seen = []

            def observe(ids, offset, cache):
                self.assertEqual(cache, offset or None)
                seen.append((offset, ids))
                end = offset + len(ids)
                return np.array([end, 0., -1.]), end

            rows = list(export.rows_for(observe, prompt, [2, 1], 3, c.PLAIN_LIMIT, 3))
            self.assertEqual(seen, [(0, prompt), (n, [2]), (n + 1, [1])])
            self.assertEqual([r[0] for r, _ in rows], [len(prompt) + i for i in range(3)])
            self.assertEqual([tok for _, tok in rows], [2, 1, 0])
        with self.assertRaisesRegex(ValueError, "budget"):
            next(export.rows_for(None, [0] * 32768, [1], 2, c.PLAIN_LIMIT, 3))

    def test_short_identity_unchanged_and_old_long_shard_rejected(self):
        for n in (4, 4096):
            meta = export.identity(dict(prompt=[1] * n), "manifest", c.PLAIN_LIMIT, "f32")
            self.assertEqual(meta["prefill_tokens"], n)
            self.assertNotIn("torch_prefill", meta)
        self.case["prompt"] = [1] * 4097
        export.export_one(*self.args, step)
        path = self.dest / (export.TORCH_FILE + ".json")
        meta = c.parse(path.read_bytes())
        self.assertEqual(meta["prefill_tokens"], 4097)
        self.assertEqual(meta.pop("torch_prefill"), c.torch_prefill())
        for bad in (meta, dict(meta, prefill_tokens=4096, tail_chunk=256),
                    dict(meta, torch_prefill=dict(c.torch_prefill(), query_block=256)),
                    dict(meta, torch_prefill=c.torch_prefill(), tail_chunk=1)):
            path.write_bytes(c.encoded(bad))
            with self.assertRaisesRegex(ValueError, "prefill"):
                export.export_one(*self.args, None)

    def test_probe_compares_aligned_logits_after_fresh_prefills(self):
        calls = []

        def fake(ids, offset, cache):
            self.assertEqual(cache, offset or None)
            calls.append((len(ids), offset))
            end = offset + len(ids)
            return np.array([1., float(offset == 4097), -1.]), end

        prompt = [0] * 4098
        stats, blocked = probe_tail.measure(fake, "blocked", prompt, [1], 3)
        self.assertGreater(stats["peak_rss_bytes"], 0)
        self.assertEqual(stats["tail_s"], 0)
        _, single = probe_tail.measure(fake, "single", prompt, [1], 3)
        self.assertEqual(calls, [(4098, 0), (1, 4098), (4096, 0), (1, 4096), (1, 4097), (1, 4098)])
        first, last = probe_tail.compare(single, blocked, len(prompt))
        self.assertEqual(first["tokens"], len(prompt))
        self.assertEqual(first["max_abs"], 1.)
        self.assertGreater(first["kl"], 0.)
        self.assertEqual(last, dict(tokens=4099, max_abs=0., kl=0., bit_equal=True, same_top1=True))

    def test_probe_32k_uses_forced_text_and_never_plain_eager(self):
        case = dict(prompt=[1] * 31745, forced=[2] * 1023)
        plan = dict(format="olala-v4", split="calibration", revision=c.REVISION, pins=c.PINS,
                    vocab=c.VOCAB, prompts={"test": case})
        self.assertEqual(probe_tail.inputs(plan, "test", 32768, True),
                         (case["prompt"] + case["forced"], []))
        self.assertEqual(probe_tail.inputs(plan, "test", 6144, False), ([1] * 6144, [1, 1]))
        for n, timing in ((4096, False), (8193, False), (32768, False), (32769, True)):
            with self.assertRaises(ValueError):
                probe_tail.inputs(plan, "test", n, timing)
        with self.assertRaises(ValueError):
            probe_tail.inputs(dict(plan, split="sealed"), "test", 6144, False)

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
                           ("manifest_sha256", "new"), ("prefill_tokens", 2), ("tail_chunk", 1)]:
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

    def test_power_requires_paired_prompts_and_nonempty_tasks(self):
        pair = dict(E=dict(mean=.001), X=dict(mean=.002))
        with self.assertRaisesRegex(ValueError, "at least two"):
            power.prompt_stats({"only": pair})
        prompts = dict.fromkeys(("a", "b"), pair)
        pilot = dict(prompts=prompts, tasks={})
        report = dict(split="pilot", manifest_sha256="key", **pilot)
        with self.assertRaisesRegex(ValueError, "nonempty downstream tasks"):
            power.pilot_design(report, report, pilot, "key", SimpleNamespace())
        with self.assertRaisesRegex(ValueError, "incomplete downstream strata"):
            downstream.evaluate({}, {})

    def test_power_and_impossible_alternatives(self):
        d = power.design(.005, .0002, .002, .001, .05, 0)
        self.assertEqual(d["primary_fixed_n"], 242)
        self.assertEqual(d["primary_n"], 255)
        self.assertEqual(d["prompts"], 256)
        self.assertAlmostEqual(d["sequential"]["inflation"], 1.0541, places=4)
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
                results[name] = dict(finish="tool_calls", content="", calls=[call], completion_tokens=144)
                self.assertFalse(downstream.grade(t, dict(results[name], finish="length")))
                for args in ('{}', '{"quantity":true}', '{"item":"x","item":"y"}'):
                    bad = dict(call, function=dict(fn, arguments=args))
                    self.assertFalse(downstream.grade(t, dict(results[name], calls=[bad])))
                self.assertFalse(downstream.grade(t, dict(results[name], calls=[call, call])))
            else:
                choice = dict(finish_reason="stop", message=dict(role="assistant", content=answer,
                                                                reasoning_content="discard"))
                results[name] = downstream.visible(dict(model="olala", choices=[choice],
                                                        usage=dict(completion_tokens=120)))
                self.assertNotIn("discard", str(results[name]))
                self.assertFalse(downstream.grade(t, dict(results[name], finish="length")))
            self.assertTrue(downstream.grade(t, results[name]))
        passed = downstream.evaluate(tasks, dict(E=results, X=results))
        self.assertEqual(passed["accuracy_E"], 1)
        self.assertTrue(passed["downstream_pass"])
        self.assertEqual(passed["by_kind"]["tools"]["E"]["completion_tokens"]["p99"], 144)
        self.assertEqual(passed["by_kind"]["code"]["X"]["completion_tokens"]["mean"], 120)
        wrong = {name: dict(result, content="wrong") for name, result in results.items()}
        failed = downstream.evaluate(tasks, dict(E=results, X=wrong))
        self.assertFalse(failed["downstream_pass"])
        self.assertEqual(failed["loss_ub95"], 1.)

    def test_downstream_format_and_legacy_exclusions(self):
        tasks = downstream.make_tasks(200, 20261217, set())
        self.assertEqual(tasks, downstream.make_tasks(200, 20261217, set()))
        seen = set()
        for t in tasks.values():
            request = t["request"]
            self.assertEqual(request["chat_template_kwargs"], {"reasoning_effort": "medium"})
            self.assertNotIn("chat_template_kwargs", downstream.wire_request(request))
            self.assertEqual((request["temperature"], request["seed"], request["max_tokens"],
                              request["stream"]), (0, 0, 1024, False))
            user = request["messages"][-1]
            self.assertEqual(user["role"], "user")
            legacy = dict(request, messages=[user], chat_template_kwargs={"enable_thinking": False})
            seen.add(downstream.task_key(legacy))
            if t["kind"] == "tools":
                self.assertEqual(len(request["messages"]), 1)
                answer = t["answer"]
                fn = dict(name="reserve", arguments=c.encoded(answer["arguments"]).decode())
                call = dict(type="function", id="call_0", function=fn)
                message = dict(role="assistant", content=None, tool_calls=[call])
                choice = dict(finish_reason="tool_calls", message=message)
                result = downstream.visible(dict(model="olala", choices=[choice],
                                                 usage=dict(completion_tokens=140)))
                self.assertTrue(downstream.grade(t, result))
                self.assertFalse(downstream.grade(t, dict(result, content="Called.")))
                args = answer["arguments"]
                fn["arguments"] = c.encoded(dict(args, quantity=str(args["quantity"]))).decode()
                self.assertFalse(downstream.grade(t, result))
            else:
                self.assertEqual(request["messages"][0]["role"], "developer")
                answer = t["answer"]
                # Never recover a substring, a repeated answer, or a truncated answer.
                for text in (f"R1={answer}", answer * 2, f"Wait, the answer is {answer}."):
                    self.assertFalse(downstream.grade(t, dict(content=text, calls=[], finish="stop")))
                self.assertFalse(downstream.grade(t, dict(content=answer, calls=[], finish="length")))
        fresh = downstream.make_tasks(200, 20261217, seen)
        self.assertTrue(seen.isdisjoint(downstream.task_key(t["request"]) for t in fresh.values()))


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
                                    pilot_per_stratum=2, pilot_tasks=8, prefill=c.PLAIN_LIMIT, exclude=[],
                                    v3=v3, serve_bin=tok, replay_bin=tok, pilot=None, power=None,
                                    calibration=None)
        with patch.object(build, "preflight"):
            build.freeze(self.args)
        self.m, self.key = c.manifest(self.args.out)

    def test_build_rejects_reuse_and_stale_binary(self):
        with patch.object(build, "preflight"), self.assertRaises(FileExistsError):
            build.freeze(self.args)
        other = self.root / "other"
        other.write_bytes(b"other")
        with self.assertRaisesRegex(ValueError, "wrong server binary"):
            downstream.run(SimpleNamespace(corpus=self.args.out, binary=other))
        with patch.object(build, "preflight", side_effect=lambda p: p.write_bytes(b"changed")):
            with self.assertRaisesRegex(ValueError, "binaries changed"):
                build.freeze(self.args)
        with self.assertRaisesRegex(ValueError, "unregistered"):
            replay.replay(SimpleNamespace(corpus=self.args.out, binary=self.args.replay_bin,
                                          arm="X"))

    def test_bad_preflight(self):
        with patch.object(build.subprocess, "run", return_value=SimpleNamespace(stdout="0 passed")):
            with self.assertRaisesRegex(ValueError, "missing Rust lever"):
                build.preflight(self.args.replay_bin)

        def stale(cmd, **kwargs):
            arm = "E" if kwargs["env"]["SARAGOSSA_OLALA_FAST"] == c.ARMS["E"] else "X"
            resolved = c.resolved_levers(arm, "sealed")
            if arm == "X":
                resolved["linear"] = "fast"
            obj = c.encoded(dict(resolved=resolved, chunk=256, quant=0)).decode()
            return SimpleNamespace(stdout=f"{cmd[1]} ... ok\nolala_v4_config={obj}\n1 passed")

        with patch.object(build.subprocess, "run", stale):
            with self.assertRaisesRegex(ValueError, "wrong Rust configuration for X"):
                build.preflight(self.args.replay_bin)

    def test_clean_arm_environment_and_precise_x(self):
        inherited = {prefix + key: "1" for prefix in ("RETI_", "SARAGOSSA_")
                     for key in ("OLALA_FAST_LINEAR", "OLALA_FAST_GROUPED_EXPERTS",
                                 "OLALA_FAST_SCAN", "OLALA_FAST_ATTENTION_TILED", "OLALA_EXACT",
                                 "OLALA_QUANT", "OLALA_PREFILL_CHUNK", "RUST_PROFILE", "FUTURE")}
        with patch.dict(os.environ, dict(inherited, PATH="keep"), clear=True):
            e = dict(PATH="keep", SARAGOSSA_OLALA_FAST="weights,reorg", SARAGOSSA_OLALA_QUANT="0",
                     SARAGOSSA_OLALA_EXACT="0", SARAGOSSA_OLALA_PREFILL_CHUNK="256")
            x = dict(e, SARAGOSSA_OLALA_FAST="weights,reorg,linear,attention,geodesic,router,"
                     "experts,scan,grouped_experts,attention_tiled",
                     SARAGOSSA_OLALA_FAST_LINEAR="precise",
                     SARAGOSSA_OLALA_FAST_GROUPED_EXPERTS="precise",
                     SARAGOSSA_OLALA_FAST_ATTENTION_TILED="precise")
            for split in ("pilot", "sealed"):
                self.assertEqual(c.arm_env("E", split), e)
                self.assertEqual(c.arm_env("X", split), x)
            self.assertEqual(c.arm_env("Xp", "pilot"), x)
            self.assertEqual(c.arm_env("X3", "pilot"), dict(e, SARAGOSSA_OLALA_FAST=c.DEV_ARMS["X3"],
                             SARAGOSSA_OLALA_FAST_ATTENTION_TILED="precise"))
            self.assertEqual(os.environ["RETI_OLALA_FAST_SCAN"], "1")

    def test_frozen_protocol_and_development_levers(self):
        self.assertEqual(set(self.m["arms"]), {"E", "X"})
        protocol = self.m["protocol"]
        self.assertEqual(protocol["torch_prefill"], dict(mode="full", query_block=512,
                                                        plain_through=4096, decode=1))
        self.assertNotIn("tail_chunk", protocol)
        self.assertEqual(c.digest(c.encoded(protocol)),
                         "58fbea85f1a66161e7051e8fe3aaf717942d46ef62eb1dde161bf37cb7909d44")
        scripts = Path(c.__file__).parent.glob("*.py")
        self.assertEqual(protocol["scripts"], {p.name: c.sha(p) for p in scripts
                                               if not p.name.startswith("test_")})
        self.assertEqual(protocol["resolved"]["X"], c.resolved_levers("Xp", "pilot"))
        for arm in c.ARMS:
            self.assertIs(protocol["resolved"][arm]["reductions"], False)
            for lever in ("linear", "grouped_experts", "attention_tiled"):
                self.assertEqual(protocol["resolved"][arm][lever], "precise" if arm == "X" else None)
        real_sha = c.sha
        with patch.object(c, "sha", lambda p: "changed" if p.name == "judge_v4.py" else real_sha(p)):
            with self.assertRaisesRegex(ValueError, "protocol"):
                c.manifest(self.args.out)
        removed = {"X1": {"linear"}, "X2": {"linear", "grouped_experts"},
                   "X3": {"linear", "grouped_experts", "scan"}, "Xa": {"attention_tiled"},
                   "Xd": {"geodesic", "router", "experts"},
                   "Xp": set(), "X1p": {"linear"}, "X2p": {"grouped_experts"}}
        self.assertEqual(set(c.DEV_ARMS), set(removed))
        switch = "SARAGOSSA_OLALA_FAST_ATTENTION_TILED"
        for arm, disabled in removed.items():
            with self.subTest(arm=arm), patch.dict(os.environ, {switch: "fast"}):
                env = c.arm_env(arm, "pilot")
                self.assertEqual(env["SARAGOSSA_OLALA_FAST"].split(","),
                                 [s for s in c.ARMS["X"].split(",") if s not in disabled])
                self.assertEqual(env.get(switch), None if arm == "Xa" else "precise")
                for name in ("linear", "grouped_experts"):
                    expected = "precise" if arm.endswith("p") else "fast"
                    self.assertEqual(env.get("SARAGOSSA_OLALA_FAST_" + name.upper()),
                                     None if name in disabled else expected)

    def test_sealed_rejects_ablations_before_replay_or_judging(self):
        # Keep all 256 hold-out prompts and shorten only their token sequences.
        prompts = {f"{s}-{i:04d}": dict(stratum=s, rows=1, prompt=[j, i], forced=[],
                                         fingerprints=[f"{s}-{i}"])
                   for j, s in enumerate(c.STRATA) for i in range(32)}
        sealed = dict(self.m, split="sealed", per_stratum=32, prompts=prompts, excluded=[self.key],
                      power=dict(prompts=256, tasks=8, pilot_sha256=self.key),
                      calibration=dict(mean_floor=.001, p99_floor=.001, margin=.01))
        corpus = self.root / "sealed"
        corpus.mkdir()
        c.seal(corpus / "manifest.json", sealed)
        with patch.object(c, "layout", return_value=[(2, 1)] * 32):
            for arm in c.DEV_ARMS:
                args = SimpleNamespace(corpus=corpus, arm=arm, candidate_arm=arm,
                                       upstream=self.root, fork=self.root, force=True)
                for action in (replay.replay, judge.judge):
                    with self.subTest(arm=arm, action=action), self.assertRaisesRegex(
                            ValueError, "pilot"):
                        action(args)
            args.candidate_arm = "X"
            args.fork = None
            with self.assertRaisesRegex(ValueError, "both bf16 controls"):
                judge.judge(args)
            args.calibration = self.root / "other.json"
            with self.assertRaisesRegex(ValueError, "cannot override sealed"):
                judge.judge(args)

    def test_downstream_same_requests_and_no_pilot_promotion(self):
        seen = {"E": [], "X": []}

        def fake_server(binary, model, arm):
            def generate(request):
                self.assertEqual(request["temperature"], 0)
                seen[arm].append(c.encoded(request))
                return dict(content="no answer", calls=[], finish="stop", completion_tokens=120)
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

    def synthetic_replays(self, *arms):
        root, m, key = self.root, self.m, self.key
        truth = root / "T"
        truth.mkdir()
        for name, case in m["prompts"].items():
            export.export_one(truth / name, case, key, m["prefill"], m["vocab"],
                              lambda *args: (np.arange(64), 1))

        def rust(cmd, env, check):
            folder = Path(env["SARAGOSSA_OLALA_DIAG_OUT"])
            name = Path(env["SARAGOSSA_OLALA_DIAG_IDS"]).parent.name
            case = m["prompts"][name]
            raw = (truth / name / export.TORCH_FILE).read_bytes()
            fast = env["SARAGOSSA_OLALA_FAST"]
            if name == "long-margin-code" and fast == c.ARMS["X"]:
                changed = np.frombuffer(raw, dtype="<f4").copy().reshape(-1, 64)
                changed[:, -1] -= 1
                raw = changed.tobytes()
            if fast == c.DEV_ARMS["X1"] and env["SARAGOSSA_OLALA_FAST_GROUPED_EXPERTS"] == "fast":
                raw = np.frombuffer(raw, dtype="<f4")[::-1].tobytes()
            (folder / judge.METAL_FILE).write_bytes(raw)
            flags = {s: s in fast.split(",") for s in c.ARMS["X"].split(",")}
            flags["attention_tiled"] = env.get("SARAGOSSA_OLALA_FAST_ATTENTION_TILED")
            for lever in ("linear", "grouped_experts"):
                flags[lever] = env.get("SARAGOSSA_OLALA_FAST_" + lever.upper())
            chunks, tail = divmod(len(case["prompt"]), 256)
            multi, linear = chunks + (tail >= 2), chunks + (tail >= 32)
            counter = dict(linear_nax=216 * linear if flags["linear"] else 0,
                           linear_precise=216 * linear if flags["linear"] == "precise" else 0,
                           grouped_precise=72 * multi if flags["grouped_experts"] == "precise" else 0,
                           tiled_scan=29 * multi if flags["scan"] else 0,
                           grouped_products=72 * multi if flags["grouped_experts"] else 0,
                           tiled_attention_steel=0,
                           tiled_attention_nax=7 * multi if flags["attention_tiled"] else 0)
            meta = dict(source="saragossa", fast=fast, resolved=dict(flags, reductions=False),
                        state_mode="upstream", quant=0, chunk=256, dispatches=counter,
                        prefill_dispatches=counter, decode_dispatches=dict.fromkeys(counter, 0),
                        rows=case["rows"], vocab=64, compute_dtype="f32", sha256=c.digest(raw),
                        ids_sha256=c.sha(truth / name / "seq.ids"),
                        ids_len=len(case["prompt"]) + case["rows"] - 1)
            (folder / (judge.METAL_FILE + ".json")).write_bytes(c.encoded(meta))

        with patch.object(replay, "verify_model"), patch.object(replay.subprocess, "run", rust):
            for arm in arms:
                replay.replay(SimpleNamespace(corpus=self.args.out, binary=self.args.replay_bin,
                                              model=root, out=root / arm, arm=arm, truth=truth))
        return SimpleNamespace(corpus=self.args.out, truth=truth, exact=root / "E",
                               candidate=root / arms[-1], candidate_arm=arms[-1],
                               upstream=None, fork=None, report=root / "kl", force=False)

    def test_sequential_readers_bind_both_controls_and_match_full_judge(self):
        args = self.synthetic_replays("E", "X")
        root = self.root
        fork = dict(source="llama.cpp", compute_dtype="bf16", manifest_sha256=self.key)
        (root / "fork").mkdir()
        (root / "upstream").mkdir()
        c.seal(root / "fork/run.json", fork)
        for name, case in self.m["prompts"].items():
            params = case, self.key, c.PLAIN_LIMIT, 64
            ids, _, meta = export.read_shard(root / "T" / name, *params)
            export.export_one(root / "upstream" / name, *params, lambda *args: (np.arange(64), 1), ids)
            path = root / "fork" / name / seq.FORK_FILE
            path.parent.mkdir()
            path.write_bytes((root / "T" / name / export.TORCH_FILE).read_bytes())
            side = Path(str(path) + ".json")
            control = dict(meta, **fork, truth_sha256=meta["sha256"])
            side.write_bytes(c.encoded(control))
        m = dict(self.m, split="sealed")
        prefix = seq.interim(root, m, self.key, list(m["prompts"])[:8])
        with patch.object(judge, "manifest", return_value=(m, self.key)):
            report = seq.full_report(SimpleNamespace(corpus=args.corpus, out=root))
        self.assertTrue(report["controls_complete"])
        seq.check_prefix(prefix, report["prompts"])
        side.write_bytes(c.encoded(dict(control, truth_sha256="changed")))
        with self.assertRaisesRegex(ValueError, "truth_sha256"):
            seq.interim(root, m, self.key, [name])

    def test_long_development_from_calibration_through_power(self):
        root, pilot, pilot_key = self.root, self.m, self.key
        self.enterContext(patch.object(long_dev, "VOCAB", 64))
        self.enterContext(patch.object(long_dev, "V3_SHA", build.V3_SHA))
        cal = root / "cal"
        (cal / "samples").mkdir(parents=True)
        prompts = {f"v3-{i:03d}": dict(fingerprints=[f"v3-{i}"]) for i in range(113)}
        for i, (name, (s, p, r)) in enumerate(c.long_layout().items()):
            prompts[name] = dict(prompt=[50 + i] * p, forced=[1] * (r - 1), stratum=s, rows=r,
                                 subset=name.split("-")[1], fingerprints=[name])
        plan = dict(format="olala-v4", split="calibration", revision=c.REVISION, pins=c.PINS,
                    vocab=64, v3_sha256=build.V3_SHA, sources_sha256=pilot["sources_sha256"],
                    tf32=False, versions=c.VERSIONS, env=export.ENV, threads=c.TORCH_THREADS,
                    prefill=c.PLAIN_LIMIT, torch_prefill=c.torch_prefill(), method=long_dev.METHOD,
                    prompts=prompts, tasks={})
        cal_key = c.seal(cal / "manifest.json", plan)
        samples = {}
        for name, case in prompts.items():
            sample = dict(name=name, manifest_sha256=cal_key)
            if name.startswith("long-"):
                sample.update(subset=case["subset"],
                              ids_sha256=c.digest(c.ids_bytes(case["prompt"] + case["forced"])),
                              truth_sha256=c.digest(np.arange(64, dtype="<f4").tobytes() * case["rows"]))
            samples[name] = sample
            c.seal(cal / "samples" / f"{name}.json", sample)
        c.seal(cal / "calibration.json", dict(manifest_sha256=cal_key, method=long_dev.METHOD,
               samples_sha256=c.digest(c.encoded(samples)), mean_floor=.01, p99_floor=.02, margin=1.))
        corpus = root / "long"
        long_dev.prepare(cal, self.args.out, corpus)
        self.m, self.key = c.manifest(corpus)
        self.assertEqual(self.m["calibration_manifest_sha256"], cal_key)
        self.assertEqual(len(self.m["prompts"]), 8)
        self.assertEqual(sum(p["rows"] for p in self.m["prompts"].values()), 2816)
        with self.assertRaisesRegex(ValueError, "no downstream"):
            downstream.run(SimpleNamespace(corpus=corpus))
        with self.assertRaisesRegex(ValueError, "pilot"):
            replay.replay(SimpleNamespace(corpus=corpus, arm="Xp"))
        with self.assertRaisesRegex(ValueError, "incomplete strata"):
            c.validate_manifest(dict(self.m, prompts=prompts))
        case = self.m["prompts"]["long-floors-chat"]
        with self.assertRaisesRegex(ValueError, "T differs"):
            export.export_one(root / "bad", case, self.key, c.PLAIN_LIMIT, 64,
                              lambda *args: (np.zeros(64), 1))
        self.assertFalse((root / "bad").exists())
        self.args.out = corpus
        args = self.synthetic_replays("E", "X")
        self.assertTrue(judge.judge(args))
        report = c.unseal(args.report)
        self.assertNotIn("kl_pass", report)
        self.assertEqual(report["split"], "long-dev")
        self.assertNotIn("mean_pass", report["prompts"]["long-margin-code"])
        self.assertEqual(report["prompts"]["long-margin-code"]["prompt_tokens"], 31745)
        # A single nonzero difference contributes 1/8 even on a 1,024-row case.
        diff = report["prompts"]["long-margin-code"]["X"]["mean"]
        self.assertEqual(report["prompts"]["long-margin-code"]["excess"], diff)
        stats = report["long_dev"]
        self.assertAlmostEqual(stats["delta"], diff / 8)
        self.assertAlmostEqual(stats["paired_sd"], diff / np.sqrt(8))
        self.assertGreater(stats["paired_sd"], .005)
        opts = SimpleNamespace(min_paired_sd=.005, min_absolute_sd=.005, delta=.0002,
                               absolute=.002, min_discordance=.05, loss=0., long_dev=(corpus, args.report))
        pair = dict(E=dict(mean=.001), X=dict(mean=.001))
        short = dict(split="pilot", manifest_sha256=pilot_key, calibration=report["calibration"],
                     prompts=dict.fromkeys(pilot["prompts"], pair))
        scores = dict(split="pilot", manifest_sha256=pilot_key,
                      tasks=dict.fromkeys(pilot["tasks"], dict(E=True, X=True)))
        design = power.pilot_design(short, scores, pilot, pilot_key, opts)
        self.assertEqual(design["paired_sd"], stats["paired_sd"])
        self.assertEqual(design["absolute_sd"], stats["absolute_sd"])
        self.assertEqual(design["long_dev"]["report_sha256"], c.sha(args.report))
        self.assertGreater(design["prompts"], 256)
        for bad_key, bad_cal in (("bad", report["calibration"]), (pilot_key, {})):
            with self.assertRaisesRegex(ValueError, "wrong long development"):
                power.long_stats(corpus, args.report, pilot, bad_key, bad_cal)
        (cal / "samples/long-margin-code.json").write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "changed artifact"):
            long_dev.prepare(cal, root / "pilot", root / "other")

    def test_only_unchanged_kl_inputs_can_cross_the_downstream_revision(self):
        old = c.protocol()
        for name in ("group_sequential.py", "sequential_v4.py"):
            del old["scripts"][name]
        old["scripts"]["downstream_v4.py"] = "0" * 64
        prior_tasks = {k: dict(v, request=dict(v["request"], max_tokens=128,
                       chat_template_kwargs={"reasoning_effort": "none"}))
                       for k, v in self.m["tasks"].items()}
        prior = dict(self.m, protocol=old, tasks=prior_tasks)
        old_key = c.seal(self.root / "manifest.json", prior)
        with self.assertRaisesRegex(ValueError, "unknown KL"):
            power.previous_kl_pilot(self.root, self.m)
        self.enterContext(patch.object(power, "KL_PROTOCOL", c.digest(c.encoded(old))))
        self.assertEqual(power.previous_kl_pilot(self.root, self.m), (prior, old_key))
        for field in ("prompts", "binaries", "tasks"):
            with self.assertRaisesRegex(ValueError, "inputs or binaries"):
                power.previous_kl_pilot(self.root, dict(self.m, **{field: {}}))
        opts = SimpleNamespace(kl_pilot=self.root, min_paired_sd=.005, min_absolute_sd=.005,
                               delta=.0002, absolute=.002, min_discordance=.05, loss=0.)
        pair = dict(E=dict(mean=.001), X=dict(mean=.001))
        kl = dict(split="pilot", manifest_sha256=old_key, prompts=dict.fromkeys(prior["prompts"], pair))
        scores = dict(split="pilot", manifest_sha256=self.key,
                      tasks=dict.fromkeys(self.m["tasks"], dict(E=True, X=True)))
        result = power.pilot_design(kl, scores, self.m, self.key, opts)
        self.assertEqual(result["kl_pilot_sha256"], old_key)
        with self.assertRaisesRegex(ValueError, "wrong paired"):
            power.pilot_design(kl, dict(scores, manifest_sha256=old_key), self.m, self.key, opts)

    def test_pilot_candidates_and_report_replacement(self):
        args = self.synthetic_replays("E", *c.DEV_ARMS)
        for arm, fast in c.DEV_ARMS.items():
            with self.subTest(arm=arm):
                args.candidate_arm, args.candidate = arm, self.root / arm
                self.assertTrue(judge.judge(args))
                report = c.unseal(args.report)
                self.assertEqual(report["candidate_arm"], arm)
                self.assertEqual(report["candidate_levers"], fast)
                self.assertEqual(report["control_kl"], {})
                self.assertEqual(report["kl_pass"], arm != "X1")
                self.assertEqual(report[f"K_{arm}"] > 0, arm == "X1")
                self.assertNotIn("K_X", report)
                with self.assertRaisesRegex(ValueError, "--candidate-arm X"):
                    power.prompt_stats(report["prompts"])
                flips = report["decisive_rows"] if arm == "X1" else 0
                self.assertEqual(report["decisive_flips"], {"E": 0, arm: flips})
                for p in report["prompts"].values():
                    self.assertIn(arm, p)
                    self.assertNotIn("X", p)
                    self.assertEqual(set(p["dispatches"]), {"E", arm})
                    self.assertEqual(set(p["sha256"]), {"T", "E", arm})
                args.force = True
        args.force = False
        with self.assertRaises(FileExistsError):
            judge.judge(args)
        self.assertEqual(c.unseal(args.report), report)

    def test_interrupted_report_replacement_rejects_mismatched_digest(self):
        path = self.root / "report"
        previous = dict(kl_pass=False, prompts={})
        c.seal(path, previous)
        replace = Path.replace

        def interrupt(source, target):
            if source.suffix == ".sha256":
                raise InterruptedError
            return replace(source, target)

        with patch.object(Path, "replace", interrupt), self.assertRaises(InterruptedError):
            judge.write_report(path, dict(previous, kl_pass=True), force=True)
        with self.assertRaisesRegex(ValueError, "changed artifact"):
            c.unseal(path)

    def test_precise_replay_rejects_missing_mixed_or_fast_products(self):
        args = self.synthetic_replays("E", "Xp")
        side = next(args.candidate.glob("*/metal-tf-logits.f32.json"))
        meta = c.parse(side.read_bytes())
        for lever, total, counter in (("linear", "linear_nax", "linear_precise"),
                                      ("grouped_experts", "grouped_products", "grouped_precise")):
            for counts in ({counter: 0}, {total: 0, counter: 0}, {counter: True}):
                altered = dict(meta["dispatches"], **counts)
                side.write_bytes(c.encoded(dict(meta, dispatches=altered, prefill_dispatches=altered)))
                with self.assertRaisesRegex(ValueError, "Rerun the Xp replay"):
                    judge.judge(args)
            for value in (True, "fast", None):
                resolved = dict(meta["resolved"], **{lever: value})
                side.write_bytes(c.encoded(dict(meta, resolved=resolved)))
                with self.assertRaisesRegex(ValueError, "lever mismatch"):
                    judge.judge(args)

    def test_sealed_dispatches_by_chunk_and_tail(self):
        x = c.resolved_levers("X", "sealed")
        for length, linear, multi in [(1, 0, 0), (2, 0, 1), (31, 0, 1), (32, 1, 1),
                                      (255, 1, 1), (256, 1, 1), (257, 1, 1), (258, 1, 2),
                                      (287, 1, 2), (288, 2, 2), (4096, 16, 16),
                                      (8192, 32, 32), (31745, 124, 124)]:
            with self.subTest(length=length):
                counts = dict(linear_nax=216 * linear, linear_precise=216 * linear,
                              grouped_products=72 * multi, grouped_precise=72 * multi,
                              tiled_scan=29 * multi, tiled_attention_nax=7 * multi,
                              tiled_attention_steel=0)
                self.assertEqual(judge.expected_dispatches(length, x), counts)
                self.assertEqual(judge.expected_dispatches(length, c.resolved_levers("E", "sealed")),
                                 dict.fromkeys(counts, 0))

    def test_sealed_rejects_fallback_extra_and_missing_dispatches(self):
        args = self.synthetic_replays("E", "X")
        for arm, root in (("E", args.exact), ("X", args.candidate)):
            side = next(root.glob("*/metal-tf-logits.f32.json"))
            meta = c.parse(side.read_bytes())
            ids = list(map(int, (args.truth / side.parent.name / "seq.ids").read_bytes().split(b",")))
            params = side.parent, ids, 128, 64, arm, "sealed"
            judge.metal(*params)
            for name, count in meta["dispatches"].items():
                for change in (count + 1, None, False):
                    counts = meta["dispatches"].copy()
                    if change is None:
                        del counts[name]
                    else:
                        counts[name] = change
                    side.write_bytes(c.encoded(dict(meta, dispatches=counts, prefill_dispatches=counts)))
                    with self.subTest(arm=arm, name=name, change=change), self.assertRaises(ValueError):
                        judge.metal(*params)
            # A matching total cannot hide a decode dispatch or an old boolean schema.
            legacy = dict(meta["resolved"], linear=arm == "X", grouped_experts=arm == "X")
            side.write_bytes(c.encoded(dict(meta, resolved=legacy)))
            with self.assertRaisesRegex(ValueError, "lever mismatch"):
                judge.metal(*params)
            if arm == "X":
                zero = dict.fromkeys(meta["dispatches"], 0)
                side.write_bytes(c.encoded(dict(meta, prefill_dispatches=zero,
                                                decode_dispatches=meta["dispatches"])))
                with self.assertRaisesRegex(ValueError, "in decode"):
                    judge.metal(*params)
                for change in (dict(linear_nax=0, linear_precise=0),
                               dict(grouped_products=0, grouped_precise=0), dict(tiled_scan=0),
                               dict(tiled_attention_nax=0, tiled_attention_steel=7)):
                    counts = dict(meta["dispatches"], **change)
                    side.write_bytes(c.encoded(dict(meta, dispatches=counts, prefill_dispatches=counts)))
                    with self.subTest(change=change), self.assertRaisesRegex(ValueError, "expected"):
                        judge.metal(*params)
                mixed = dict(meta["dispatches"], tiled_attention_nax=4, tiled_attention_steel=3)
                side.write_bytes(c.encoded(dict(meta, dispatches=mixed, prefill_dispatches=mixed)))
                judge.metal(*params[:-1], "pilot")

    def test_old_protocol_and_incomplete_binary_pins_are_rejected(self):
        old = dict(self.m["protocol"])
        del old["resolved"]
        for i, change in enumerate((dict(protocol=old), dict(arms=c.ARMS | c.DEV_ARMS),
                                    dict(binaries={"replay": "0" * 64}),
                                    dict(binaries=dict(self.m["binaries"], serve="bad")))):
            bad = self.root / f"bad-{i}"
            bad.mkdir()
            c.seal(bad / "manifest.json", dict(self.m, **change))
            with self.assertRaisesRegex(ValueError, "protocol|identity"):
                c.manifest(bad)

    def test_only_the_pinned_short_pilot_can_reuse_old_dumps(self):
        old = c.protocol()
        del old["torch_prefill"]
        del old["scripts"]["probe_tail.py"]
        old["scripts"]["export_v4.py"] = "0" * 64
        pilot = dict(self.m, protocol=old)
        path = self.root / "manifest.json"
        key = c.seal(path, pilot)
        with self.assertRaisesRegex(ValueError, "protocol"):
            c.manifest(self.root)
        with patch.object(c, "PRE_TAIL_PROTOCOL", c.digest(c.encoded(old))):
            self.assertEqual(c.manifest(self.root), (pilot, key))
            self.assertFalse(c.matching_protocol(dict(pilot, prefill=255)))
            self.assertFalse(c.matching_protocol(dict(pilot, split="sealed")))
            with patch.object(c, "CHUNK", 128):
                self.assertFalse(c.matching_protocol(pilot))

    def test_hybrid_pilot_compatibility_stops_at_plain_eager_limit(self):
        old = c.protocol()
        del old["torch_prefill"]
        old["tail_chunk"] = 256
        old["scripts"]["probe_tail.py"] = "0" * 64
        pilot = dict(self.m, protocol=old)
        with patch.object(c, "HYBRID_PROTOCOL", c.digest(c.encoded(old))):
            self.assertTrue(c.matching_protocol(pilot))
            self.assertFalse(c.matching_protocol(dict(pilot, split="sealed")))
            long = dict(pilot, prompts={"x": dict(prompt=[1] * 4097)})
            self.assertFalse(c.matching_protocol(long))

    def test_pilot_resume_and_strict_identity(self):
        args = self.synthetic_replays("E", "X2")
        resume = SimpleNamespace(corpus=args.corpus, truth=args.truth, binary=self.args.replay_bin,
                                 model=self.root, arm="X2", out=args.candidate)
        with patch.object(replay, "verify_model"), patch.object(replay.subprocess, "run") as run:
            replay.replay(resume)
            run.assert_not_called()
        self.assertTrue(judge.judge(args))
        original = c.unseal(args.report)
        self.assertEqual(original["manifest_sha256"], self.key)
        args.force = True
        args.candidate_arm = "X1"
        with self.assertRaisesRegex(ValueError, "Rerun the X1 replay"):
            judge.judge(args)
        args.candidate_arm = "X2"
        identity = c.unseal(args.candidate / "run.json")
        for field in ("manifest_sha256", "binary_sha256"):
            wrong = self.root / field
            wrong.mkdir()
            c.seal(wrong / "run.json", dict(identity, **{field: "other"}))
            with self.assertRaisesRegex(ValueError, "wrong X2 replay identity"):
                judge.judge(SimpleNamespace(**dict(vars(args), candidate=wrong)))
        side = next(args.candidate.glob("*/metal-tf-logits.f32.json"))
        meta = c.parse(side.read_bytes())
        counts = dict(meta["dispatches"], grouped_products=1)
        for change in (dict(fast=c.ARMS["X"]), dict(resolved=dict(meta["resolved"], linear=True)),
                       dict(dispatches=counts, prefill_dispatches=counts), dict(ids_sha256="bad")):
            side.write_bytes(c.encoded(dict(meta, **change)))
            with self.assertRaisesRegex(ValueError, "Rerun the X2 replay"):
                judge.judge(args)
        self.assertEqual(c.unseal(args.report), original)
        with patch.object(replay, "verify_model"), patch.object(replay.subprocess, "run") as run:
            with self.assertRaisesRegex(ValueError, "wrong ids_sha256"):
                replay.replay(resume)
            run.assert_not_called()

    def test_complete_replay_and_corruption(self):
        root, m, key = self.root, self.m, self.key
        args = self.synthetic_replays("E", "X")
        plan = dict(split="calibration", torch_prefill=c.torch_prefill(), prefill=c.PLAIN_LIMIT,
                    prompts={"other": dict(fingerprints=["unused"])})
        cal_key = c.seal(root / "manifest.json", plan)
        args.calibration = root / "calibration.json"
        sha = c.seal(args.calibration, dict(mean_floor=.001, p99_floor=.001, margin=.01,
                                           manifest_sha256=cal_key))
        self.assertTrue(judge.judge(args))
        report = c.unseal(args.report)
        self.assertEqual(report["calibration"]["sha256"], sha)
        self.assertNotIn("candidate_arm", report)
        self.assertEqual(report["K_X"], 0.)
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
        with self.assertRaisesRegex(ValueError, "in decode"):
            judge.judge(args)
        side.write_bytes(c.encoded(dict(meta, dispatches=zero, prefill_dispatches=zero)))
        with self.assertRaisesRegex(ValueError, "expected 216 linear_nax"):
            judge.judge(args)


if __name__ == "__main__":
    unittest.main()
