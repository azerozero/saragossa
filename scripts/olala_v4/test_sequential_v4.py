"""Offline primary design, paired channels and sealed run state machine."""

from contextlib import redirect_stdout
import io
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c
import downstream_v4 as downstream
import group_sequential as gs
import judge_v4 as judge
import power_v4 as power
import sequential_v4 as seq


class Design(unittest.TestCase):
    def test_planning_and_actual_looks(self):
        for sd in (.005, .006, .02, .05):
            d = power.design(sd, .0002, .005, .002, .05, 0)
            n, s = d["prompts"], d["sequential"]
            self.assertEqual(n % 8, 0)
            self.assertEqual([look["prompts"] for look in s["looks"]], [8, 16, 32, n])
            self.assertEqual(s["looks"][-1]["alpha_spent"], .05)
            self.assertAlmostEqual(sum(k["alpha_increment"] for k in s["looks"]), .05)
            self.assertGreater(s["inflation"], 1.)
            self.assertAlmostEqual(gs.confirmation_power(s["looks"], s["drift"]), .8, places=9)
            self.assertGreaterEqual(n, d["primary_n"])
            self.assertEqual(d["primary_n"], math.ceil(
                s["inflation"] * (gs.FIXED_DRIFT * sd / (c.EXCESS - .0002))**2))
            self.assertEqual(d["tasks"], 3200)
            c.encoded(d)  # No infinities even for numerically unreachable early tails.

    def test_independent_simulation_of_crossings_and_binding_power(self):
        # Also test evenly spaced looks: their overlap is substantial, and
        # using marginal cumulative quantiles would overspend alpha.
        rng = np.random.default_rng(42)
        increments = rng.standard_normal((300_000, 4))
        for times in ([.25, .50, .75, 1.], [8/256, 16/256, 32/256, 1.]):
            cuts = list(gs.efficacy(times))
            z = (increments * np.sqrt(np.diff([0., *times]))).cumsum(axis=1) / np.sqrt(times)
            hit = np.maximum.accumulate(z >= [k["efficacy_z"] for k in cuts], axis=1)
            np.testing.assert_allclose(hit.mean(axis=0), [gs.spending(t) for t in times], atol=.002)
        alt = z + gs.schedule(256)["drift"] * np.sqrt(times)
        passed = (alt[:, :-1] >= -gs.Z95).all(axis=1) & (alt[:, -1] >= cuts[-1]["efficacy_z"])
        self.assertAlmostEqual(passed.mean(), .8, delta=.003)

    def test_strict_futility_and_only_primary(self):
        first = gs.schedule(256)["looks"][0]
        se = .005 / math.sqrt(8)
        for diff, outcome in ((-12, "efficacy"), (0, "continue"), (1.64, "continue"),
                              (1.65, "futility")):
            stat = gs.analyse(first, c.EXCESS + se * diff, .005)
            self.assertEqual(stat["decision"], outcome)
            self.assertGreater(stat["se"], 0.)
        rng = np.random.default_rng(91)
        t, e, x = rng.normal(size=(3, 27, 16)).astype("<f4")
        cal = dict(margin=.1, mean_floor=.01, p99_floor=.01)
        means = seq.primary_means(t, dict(E=e, X=x))
        full = judge.measure(t, dict(E=e, X=x), cal)
        self.assertEqual(means, {a: dict(mean=full[a]["mean"]) for a in c.ARMS})


class Generation(unittest.TestCase):
    def test_final_only_and_censored_usage(self):
        t = downstream.make_tasks(4, 17, set())["arithmetic-00000"]
        msg = dict(role="assistant", content=None, reasoning_content=t["answer"])
        choice = dict(message=msg, finish_reason="stop")
        response = dict(model="olala", choices=[choice], usage=dict(completion_tokens=120))
        result = downstream.visible(response)
        self.assertFalse(downstream.grade(t, result))
        self.assertNotIn("reasoning_content", result)
        msg.update(content=t["answer"], reasoning_content="irrelevant")
        self.assertTrue(downstream.grade(t, downstream.visible(response)))
        choice["finish_reason"] = "length"
        self.assertFalse(downstream.grade(t, downstream.visible(response)))
        for bad in (True, 1.5, -1, 1025):
            with self.assertRaises(ValueError):
                downstream.visible(dict(response, usage=dict(completion_tokens=bad)))
        for change in (dict(max_tokens=128), dict(temperature=.1),
                       dict(chat_template_kwargs=dict(reasoning_effort="none"))):
            with self.assertRaisesRegex(ValueError, "generation protocol"):
                downstream.wire_request(dict(t["request"], **change))

    def test_p99_nearest_rank_per_kind_and_arm(self):
        names = list(range(100))
        results = {i: dict(finish="stop", completion_tokens=i + 1) for i in names}
        results[99] = dict(finish="length", completion_tokens=1024)
        counts = downstream.diagnostics(names, {i: dict(X=i < 99) for i in names}, dict(X=results), "X")
        self.assertEqual(counts["correct"], 99)
        self.assertEqual(counts["length_rate"], .01)
        self.assertEqual(counts["finishes"], dict(stop=99, length=1))
        self.assertEqual(counts["completion_tokens"]["p99"], 99)
        self.assertEqual(counts["completion_tokens"]["max"], 1024)


class Sequence(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        binary = root / "synthetic"
        binary.write_bytes(b"fake")
        self.args = SimpleNamespace(corpus=root, out=root / "run", binary=binary,
                                    lib=root / "lib", complete_gates=False)
        plan = power.design(.005, .0002, .005, .002, .05, 0)
        prompts = {f"{s}-{i}": dict(prompt=range(p), stratum=s)
                   for s in c.STRATA for i, (p, _) in enumerate(c.layout(plan["prompts"] // 8))}
        self.m = dict(prompts=prompts, tasks=range(plan["tasks"]), split="sealed",
                      binaries=dict(replay=c.sha(binary)), power=plan, calibration={"margin": .1})
        self.groups = gs.batches(prompts)
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(patch.object(seq, "manifest", return_value=(self.m, "key")))
        self.first = 0.
        self.short = 0.
        self.secondary = True

    def data(self, names, final=False):
        rows = {}
        for k in names:
            d = self.first if k in self.groups[0] else self.short if k in self.groups[3] else 0.
            p = dict(E=dict(mean=max(-d, 0.)), X=dict(mean=max(d, 0.)), sha256={"T": k})
            if final:
                p["E"].update(flips=0)
                p["X"].update(flips=0)
                p.update(stratum=self.m["prompts"][k]["stratum"], decisive_rows=1,
                         p99_pass=self.secondary, mean_pass=True)
            rows[k] = p
        return rows

    def final(self, args):
        rows = self.data(self.m["prompts"], True)
        return dict(judge.gates(rows), prompts=rows, split="sealed", manifest_sha256="key",
                    controls_complete=True, calibration=self.m["calibration"])

    def execute(self):
        with patch.object(seq, "run_tier") as run, patch.object(seq, "full_report", self.final), \
                patch.object(seq, "interim", side_effect=lambda *a: self.data(a[-1])):
            status = seq.run(self.args)
        return status, [call.args[1] for call in run.call_args_list]

    def test_all_five_streams_receive_the_same_ordered_tier(self):
        lengths = [len(self.m["prompts"][name]["prompt"]) for group in self.groups for name in group]
        self.assertEqual(lengths, sorted(lengths, reverse=True))
        self.assertEqual(list(map(len, self.groups[:3])), [8, 8, 16])
        with patch.object(seq.subprocess, "run") as process:
            seq.run_tier(self.args, self.groups[1])
        commands = [call.args[0] for call in process.call_args_list]
        self.assertEqual([cmd[3].name for cmd in commands], [
            "export_v4.py", "export_v4.py", "fork_export_v4.py", "replay_v4.py", "replay_v4.py"])
        self.assertIn("--truth", commands[1])
        self.assertIn("E", commands[3])
        self.assertIn("X", commands[4])
        for cmd in commands:
            self.assertEqual([cmd[i+1] for i, a in enumerate(cmd) if a == "--case"], self.groups[1])

    def test_binding_futility_is_sticky(self):
        self.first = .005
        with patch.object(judge, "gates", side_effect=AssertionError):
            self.assertEqual(self.execute(), (1, self.groups[:1]))
            self.args.complete_gates = True
            self.assertEqual(self.execute(), (1, []))
        report = c.unseal(self.args.out / "look-1.json")
        self.assertNotIn("kl_pass", report)
        self.assertNotIn("gates", report)
        self.assertEqual(report["look"]["decision"], "futility")
        with self.assertRaisesRegex(ValueError, "expected final"):
            seq.require_final(self.args.out / "look-1.json", self.m, "key")
        with self.assertRaisesRegex(ValueError, "futility"):
            seq.require_final(self.args.out / "look-4.json", self.m, "key")

    def test_efficacy_alone_cannot_qualify(self):
        self.first = -.025
        self.assertEqual(self.execute(), (2, self.groups[:1]))
        self.assertEqual(c.unseal(self.args.out / "look-1.json")["look"]["decision"], "efficacy")
        self.args.complete_gates = True
        self.secondary = False
        self.assertEqual(self.execute(), (1, self.groups[1:]))
        self.assertFalse(c.unseal(self.args.out / "look-4.json")["gates"]["p99"])
        with self.assertRaisesRegex(ValueError, "KL gates"):
            seq.require_final(self.args.out / "look-4.json", self.m, "key")

    def test_adjusted_primary_can_fail_despite_naive_bootstrap(self):
        self.short = .0008
        self.assertTrue(self.final(self.args)["gates"]["primary"])
        self.assertEqual(self.execute(), (1, self.groups))
        self.assertFalse(c.unseal(self.args.out / "look-4.json")["gates"]["primary"])

    def test_complete_replay_and_reject_corrupt_history(self):
        self.assertEqual(self.execute(), (0, self.groups))
        self.assertEqual(self.execute(), (0, []))
        path = self.args.out / "look-4.json"
        seq.require_final(path, self.m, "key")
        report = c.unseal(path)
        self.assertEqual(report["look"]["index"], 4)
        self.assertTrue(report["kl_pass"])
        with self.assertRaisesRegex(ValueError, "expected final"):
            seq.require_final(self.args.out / "old.json", self.m, "key")
        (self.args.out / "look-2.json").write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "changed artifact"):
            seq.require_final(path, self.m, "key")
        with self.assertRaisesRegex(ValueError, "changed artifact"):
            self.execute()


if __name__ == "__main__":
    unittest.main()
