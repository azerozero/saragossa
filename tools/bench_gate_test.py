"""Sensor admission tests with no real system or GPU probes."""

from contextlib import ExitStack, redirect_stdout
import io
from itertools import product
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_gate as gate  # noqa: E402


class Admission(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name) / "run"
        self.out.mkdir()
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(os.environ, clear=True, GPU_LOCK_HELD="fake",
                                       XTASK_OUT=str(self.out)))
        stack.enter_context(patch.object(gate.os, "getppid", return_value=20))
        stack.enter_context(patch.object(gate.os, "getpid", return_value=30))
        stack.enter_context(redirect_stdout(io.StringIO()))
        self.sleep = stack.enter_context(patch.object(gate.time, "sleep"))
        self.snapshot = gate.snapshot
        self.sample = stack.enter_context(patch.object(gate, "snapshot"))
        self.good = dict(on_ac=True, low_power=False, power_errors=[], pressure=0,
                         raw="ok", gpu_temp_c=50, throttled=False, load1=1.99, busiest_cpu=50,
                         busiest=dict(pid=12, ppid=1, comm="other", cpu=50))

    def busy_state(self, cpu):
        return dict(self.good, busiest_cpu=cpu, busiest=dict(self.good["busiest"], cpu=cpu))

    def test_numeric_cpu_and_missing_processes(self):
        table = "1 0 1.2 launchd\n2 1 50,1 /Applications/Busy App\n"
        with patch.object(gate.subprocess, "check_output", return_value=table):
            self.assertEqual(gate.busiest(), dict(pid=2, ppid=1, comm="Busy App", cpu=50.1))
        with patch.object(gate.subprocess, "check_output", return_value=""):
            with self.assertRaises(ValueError):
                gate.busiest()

    def test_probe_descendants_and_sampler_are_not_competitors(self):
        table = ("31 30 180 ps\n30 20 95 gate\n20 1 90 probe\n32 20 86 helper\n"
                 "12 1 32 other\n1 0 1 launchd\n")
        with patch.object(gate.subprocess, "check_output", return_value=table):
            self.assertEqual(gate.busiest()["cpu"], 32)

    def test_controller_bounds_the_tree_including_relays_but_not_its_launcher(self):
        table = ("31 30 180 ps\n30 20 95 gate\n20 19 120 libtest\n32 20 110 helper\n"
                 "33 18 115 relay\n34 33 130 logger\n19 18 125 cargo\n18 17 111 xtask\n"
                 "17 16 104 python3\n16 15 105 xtask\n35 16 112 relay\n"
                 "15 1 97 /Applications/Launcher\n36 15 80 cargo\n1 0 1 launchd\n")
        with patch.dict(os.environ, XTASK_HARNESS_PID="16"), \
                patch.object(gate.subprocess, "check_output", return_value=table) as ps:
            for measured in (False, True):
                self.assertEqual(gate.busiest(competitors_only=measured),
                                 dict(pid=15, ppid=1, comm="Launcher", cpu=97))
            ps.return_value = table.replace("15 1 97", "15 1 2")
            self.assertEqual(gate.busiest(competitors_only=True)["pid"], 36)

    def test_stale_or_system_root_never_excludes_unrelated_processes(self):
        table = ("30 20 95 gate\n20 18 120 libtest\n18 1 3 xtask\n1 0 1 launchd\n"
                 "7 1 2 editor\n8 7 87 helper\n")
        for root in ("0", "1", "7", "99"):
            with self.subTest(root=root), patch.dict(os.environ, XTASK_HARNESS_PID=root), \
                    patch.object(gate.subprocess, "check_output", return_value=table):
                self.assertEqual(gate.busiest(competitors_only=True)["pid"], 8)

    def test_background_services_remain_competitors(self):
        for comm in ("mediaanalysisd", "mds_stores", "ospredictiond"):
            table = f"1 0 1 launchd\n8 1 107.6 /System/{comm}\n"
            with self.subTest(comm=comm), patch.object(gate.subprocess, "check_output", return_value=table):
                self.assertEqual(gate.busiest(competitors_only=True),
                                 dict(pid=8, ppid=1, comm=comm, cpu=107.6))

    def test_only_competitor_samples_discount_exact_system_names(self):
        table = ("0 0 180 kernel_task\n1 0 1 launchd\n5 1 89 /System/WindowServer\n"
                 "6 42 100 /Metal Services/MTLCompilerService\n7 1 78 powerd\n"
                 "8 1 99 /opt/Local Helper\n9 1 32 WindowServerBackup\n")
        with patch.dict(os.environ, XTASK_ALLOW_DAEMONS='["Local Helper","kernel_task"]'), \
                patch.object(gate.subprocess, "check_output", return_value=table) as ps:
            self.assertEqual(gate.busiest()["cpu"], 180)
            self.assertEqual(gate.busiest(competitors_only=True)["cpu"], 100)
            ps.return_value = table.replace("6 42", "6 1")
            self.assertEqual(gate.busiest(competitors_only=True)["cpu"], 32)
            ps.return_value += "10 42 71 /opt/Local Helper\n"
            self.assertEqual(gate.busiest(competitors_only=True)["cpu"], 71)
            ps.return_value += "12 1 77 kernel_task\n13 42 92 WindowServer\n"
            self.assertEqual(gate.busiest(competitors_only=True)["cpu"], 92)
            ps.return_value += "14 1 97 kernel_task\n"
            self.assertEqual(gate.busiest(competitors_only=True)["cpu"], 97)
            ps.return_value += "11 1 105 /Applications/Compiler\n"
            self.assertEqual(gate.busiest(competitors_only=True)["cpu"], 105)

    def test_closing_snapshot_uses_the_same_filter_as_slot_sampling(self):
        self.sample.side_effect = self.snapshot
        power = dict(on_ac=True, low_power=False, errors=[])
        thermal = dict(raw="ok", gpu_temp_c=55, pressure=0, throttled=False)
        table = "1 0 1 launchd\n8 1 97 /System/WindowServer\n9 1 21 other\n"
        with patch.object(gate.sensors, "power_state", return_value=power), \
                patch.object(gate.sensors, "thermal", return_value=thermal), \
                patch.object(gate.os, "getloadavg", return_value=(8, 2, 1)), \
                patch.object(gate.subprocess, "check_output",
                             side_effect=["{}", table, "{}", table + "10 1 74 editor\n"]), \
                redirect_stdout(io.StringIO()) as log:
            gate.admit("end")
            self.assertIn('"peak_competitor_cpu": 21.0', log.getvalue())
            self.assertIn('"load1": 8', log.getvalue())
            with self.assertRaisesRegex(SystemExit, "pid=10 ppid=1 comm=editor cpu=74.0%"):
                gate.admit("end", dict(pid=4, ppid=1, comm="previous", cpu=61))
        end = [json.loads(line.split(" ", 1)[1]) for line in log.getvalue().splitlines()
               if line.startswith("XTASK_SENSOR ")][-1]
        self.assertEqual(end["peak_competitor"], dict(pid=10, ppid=1, comm="editor", cpu=74))
        self.assertEqual(end["busiest"], end["peak_competitor"])

    def test_cpu_timeout_names_the_process_in_fault_and_veto(self):
        self.sample.return_value = self.busy_state(88.5)
        with patch.object(gate.time, "monotonic", side_effect=[0, 1800]), \
                redirect_stdout(io.StringIO()) as log:
            with self.assertRaisesRegex(SystemExit, "load gate timeout"):
                gate.admit("start")
        fault, veto = [line.split(" ", 1) for line in log.getvalue().splitlines() if line]
        self.assertEqual(fault[0], "XTASK_GATE_FAULT")
        self.assertEqual(json.loads(fault[1])["busiest"], self.sample.return_value["busiest"])
        self.assertEqual(veto[0], "XTASK_VETO")
        self.assertIn("pid=12 ppid=1 comm=other cpu=88.5%", json.loads(veto[1])["reason"])

    def test_slot_records_transient_competitor_and_vetoes_at_end(self):
        self.sample.return_value = self.good
        peak = dict(pid=44, ppid=2, comm="Busy App", cpu=107.6)
        later = dict(pid=45, ppid=1, comm="editor", cpu=72)
        with patch.dict(os.environ, XTASK_GATE_PREFIX="[gate-1] "), \
                patch.object(gate.select, "select", side_effect=[([], [], [])] * 2 + [([1], [], [])]), \
                patch.object(gate, "busiest", side_effect=[peak, later]) as busiest, \
                patch.object(gate.sys, "stdin", io.StringIO("end\n")), \
                redirect_stdout(io.StringIO()) as log:
            with self.assertRaisesRegex(SystemExit, "competitor"):
                gate.slot()
        start, end, veto = [json.loads(line.split(" ", 1)[1]) for line in log.getvalue().splitlines()
                            if line.startswith(("XTASK_SENSOR ", "XTASK_VETO "))]
        self.assertEqual(start["busiest"], end["busiest"])
        self.assertEqual(end["busiest_cpu"], 50)
        self.assertEqual(end["peak_competitor_cpu"], 107.6)
        self.assertEqual(end["peak_competitor"], peak)
        self.assertEqual(veto["reason"], "competitor exceeded 50% CPU "
                                         "(pid=44 ppid=2 comm=Busy App cpu=107.6%)")
        self.assertEqual([call.kwargs for call in busiest.call_args_list],
                         [dict(competitors_only=True)] * 2)
        markers = [line for line in log.getvalue().splitlines() if line.startswith("[gate-1] ")
                   or line == "XTASK_READY"]
        self.assertEqual(markers, ["[gate-1] XTASK_GATE_WAIT", "[gate-1] XTASK_GATE_DONE",
                                   "XTASK_READY", "[gate-1] XTASK_GATE_WAIT", "[gate-1] XTASK_GATE_DONE"])

    def test_load_only_delays_admission_and_failed_request_skips_end(self):
        high = dict(self.good, load1=12)
        self.sample.side_effect = [high, self.good, high, self.busy_state(50.1)]
        gate.admit("start")
        self.sleep.assert_called_once_with(5)
        gate.admit("end")
        with self.assertRaisesRegex(SystemExit, "competitor"):
            gate.admit("end")
        self.sample.reset_mock()
        self.sample.side_effect = None
        self.sample.return_value = self.good
        with patch.object(gate.select, "select", return_value=([1], [], [])), \
                patch.object(gate.sys, "stdin", io.StringIO()):
            gate.slot()
        self.sample.assert_called_once()

    def assert_sensor_error(self, phase, run):
        with redirect_stdout(io.StringIO()) as log, \
                self.assertRaisesRegex(SystemExit, "sensor_error"):
            run()
        lines = [line for line in log.getvalue().splitlines() if line.startswith("XTASK_VETO ")]
        self.assertEqual(len(lines), 1)
        record = json.loads(lines[0].split(" ", 1)[1])
        self.assertEqual((record["phase"], record["reason"]), (phase, "sensor_error"))
        self.assertNotIn("NaN", log.getvalue())
        return record

    def test_sensor_exceptions_and_invalid_numbers_become_vetoes(self):
        self.sample.side_effect = self.snapshot
        power = dict(on_ac=True, low_power=False, errors=[])
        with patch.object(gate.sensors, "power_state", return_value=power), \
                patch.object(gate.sensors, "thermal", return_value={}), \
                patch.object(gate.subprocess, "check_output") as read:
            for samples in [[gate.subprocess.TimeoutExpired("macmon", 5)], ["{"],
                            ['{"temp":{"gpu_temp_avg":NaN}}'],
                            ["{}", gate.subprocess.TimeoutExpired("ps", 5)],
                            ["{}", "1 0 NaN launchd"], ["{}", "bad row"]]:
                with self.subTest(samples=samples):
                    read.side_effect = samples
                    self.assert_sensor_error("end", lambda: gate.admit("end"))
        self.sample.side_effect = None
        for field in ["gpu_temp_c", "load1", "busiest_cpu"]:
            self.sample.return_value = dict(self.good, **{field: float("nan")})
            self.assert_sensor_error("end", lambda: gate.admit("end"))

    def test_admission_repolls_faults_and_requires_a_clean_reading(self):
        for phase in ["rest", "start"]:
            with self.subTest(phase=phase), redirect_stdout(io.StringIO()) as log:
                self.sleep.reset_mock()
                rejected = [
                    dict(self.good, pressure=None),
                    dict(self.good, on_ac=False), dict(self.good, low_power=True),
                    dict(self.good, throttled=True), dict(self.good, load1=2),
                    dict(self.good, gpu_temp_c=51), self.busy_state(51),
                ]
                self.sample.side_effect = [FileNotFoundError("macmon"), *rejected, self.good]
                gate.admit(phase)
                self.assertEqual([c.args[0] for c in self.sleep.call_args_list],
                                 ([45] if phase == "rest" else []) + [5] * (1 + len(rejected)))
                records = [line.split(" ", 1) for line in log.getvalue().splitlines() if line]
                faults = [dict(phase=phase, error="sensor_error")]
                faults.extend(dict(phase=phase, **state) for state in rejected)
                self.assertEqual([(kind, json.loads(data)) for kind, data in records],
                                 [("XTASK_GATE_FAULT", fault) for fault in faults]
                                 + [("XTASK_SENSOR", dict(phase=phase, **self.good))])

    def test_admission_faults_share_the_load_deadline_and_veto_once(self):
        for phase in ["rest", "start"]:
            for fault, reason in [(FileNotFoundError("macmon"), "sensor_error"),
                                  (dict(self.good, gpu_temp_c=None), "sensor_error"),
                                  (dict(self.good, on_ac=False), "AC power")]:
                with self.subTest(phase=phase, reason=reason), \
                        patch.object(gate.time, "monotonic", side_effect=[10, 10, 1805, 1808, 1810]), \
                        redirect_stdout(io.StringIO()) as log:
                    self.sample.side_effect = [dict(self.good, load1=3), fault]
                    with self.assertRaisesRegex(SystemExit, reason):
                        gate.admit(phase)
                    self.sleep.assert_called_with(2)
                    records = [json.loads(line.split(" ", 1)[1]) for line in log.getvalue().splitlines()
                               if line.startswith("XTASK_VETO ")]
                    self.assertEqual(len(records), 1)
                    self.assertEqual(records[0]["phase"], phase)
                    self.assertTrue(records[0]["reason"].startswith(reason))

    def test_slot_sensor_failure_survives_until_end_and_keeps_slot(self):
        self.sample.return_value = self.good
        with patch.dict(os.environ, XTASK_SLOT='{"slot":2}'), \
                patch.object(gate.select, "select", return_value=([], [], [])), \
                patch.object(gate, "busiest", side_effect=gate.subprocess.TimeoutExpired("ps", 5)), \
                patch.object(gate.sys, "stdin", io.StringIO("end\n")):
            self.assertEqual(self.assert_sensor_error("end", gate.slot)["slot"], {"slot": 2})

    def test_last_reading_must_pass_all_limits(self):
        self.sample.side_effect = [dict(self.good, load1=2), self.busy_state(50.1),
                                   dict(self.good, gpu_temp_c=51), self.good]
        gate.admit("rest")
        self.sleep.assert_any_call(45)
        self.assertEqual(self.sample.call_count, 4)

    def test_start_cooldown_veto_identifies_the_slot_before_ready(self):
        self.sample.return_value = dict(self.good, gpu_temp_c=51)
        for i, warm in product(range(4), [True, False]):
            slot = dict(block=2, slot=i, arm="ABBA"[i], warm=warm)
            with self.subTest(slot=slot), patch.dict(os.environ, XTASK_SLOT=json.dumps(slot)), \
                    patch.object(gate.time, "monotonic", side_effect=[0, 0, 295, 300]), \
                    redirect_stdout(io.StringIO()) as log:
                with self.assertRaisesRegex(SystemExit, "cooldown timeout"):
                    gate.slot()
                self.assertNotIn("XTASK_READY", log.getvalue())
                vetoes = [json.loads(line.split(" ", 1)[1]) for line in log.getvalue().splitlines()
                          if line.startswith("XTASK_VETO ")]
                self.assertEqual(vetoes, [dict(phase="start", reason="cooldown timeout", slot=slot)])

    def test_independent_quiet_windows(self):
        for directory in (self.out, self.out.parent):
            marker = directory / "PAUSE.quiet.test"
            marker.touch()
            with self.assertRaisesRegex(SystemExit, "campaign paused"):
                gate.admit("start")
            marker.unlink()
        self.sample.assert_not_called()

    def test_timeout_and_pause(self):
        self.sample.return_value = self.good
        with patch.object(gate.time, "monotonic", side_effect=[0, 1800]):
            with self.assertRaises(SystemExit):
                gate.admit("start")
        (self.out.parent / "PAUSE").touch()
        with self.assertRaises(SystemExit):
            gate.admit("start")

    def test_heat_rise_is_visible_but_throttling_and_unknowns_veto(self):
        self.sample.return_value = dict(self.good, gpu_temp_c=65)
        gate.admit("end")
        for field in [dict(throttled=True), dict(pressure=None), dict(pressure=1),
                      dict(gpu_temp_c=None), dict(low_power=True), dict(on_ac=None)]:
            self.sample.return_value = dict(self.good, **field)
            with self.assertRaises(SystemExit):
                gate.admit("end")


if __name__ == "__main__":
    unittest.main()
