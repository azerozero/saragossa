"""Sensor admission tests with no real system or GPU probes."""

from contextlib import ExitStack, redirect_stdout
import io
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
        stack.enter_context(patch.dict(os.environ, GPU_LOCK_HELD="fake", XTASK_OUT=str(self.out)))
        stack.enter_context(redirect_stdout(io.StringIO()))
        self.sleep = stack.enter_context(patch.object(gate.time, "sleep"))
        self.sample = stack.enter_context(patch.object(gate, "snapshot"))
        self.good = dict(on_ac=True, low_power=False, power_errors=[], pressure=0,
                         raw="ok", gpu_temp_c=50, throttled=False, load1=1.99, busiest_cpu=50)

    def test_numeric_cpu_and_missing_processes(self):
        with patch.object(gate.subprocess, "check_output", return_value="1 1.2\n2 50,1\n"):
            self.assertEqual(gate.busiest(), 50.1)
        with patch.object(gate.subprocess, "check_output", return_value=""):
            with self.assertRaises(ValueError):
                gate.busiest()

    def test_last_reading_must_pass_all_limits(self):
        self.sample.side_effect = [dict(self.good, load1=2), dict(self.good, busiest_cpu=50.1),
                                   dict(self.good, gpu_temp_c=51), self.good]
        gate.admit("rest")
        self.sleep.assert_any_call(45)
        self.assertEqual(self.sample.call_count, 4)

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
