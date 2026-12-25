"""Real foreground commands in a private slot root. No Cargo or GPU."""

import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest

TOOL = Path(__file__).with_name("build_slot.sh").resolve()
PYTHON = [sys.executable, "-I", "-B", "-c"]
TARGET = "import os; print(os.environ['CARGO_TARGET_DIR'])"


class Slots(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="build slots ")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.env = dict(os.environ, BUILD_SLOT_ROOT=str(self.root), BUILD_SLOT="")

    def start(self, code, slot="", wait=False, cwd=None):
        proc = subprocess.Popen([TOOL, *(["--wait"] if wait else []), "--", *PYTHON, code],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                env=dict(self.env, BUILD_SLOT=slot), cwd=cwd)
        self.addCleanup(self.stop, proc)
        return proc

    @staticmethod
    def stop(proc):
        if proc.poll() is None:
            proc.terminate()
        proc.communicate(timeout=5)

    def finish(self, proc, expected=0):
        out, err = proc.communicate(timeout=6)
        self.assertEqual(proc.returncode, expected, err)
        return out.strip()

    def hold(self, slot):
        ready = self.root / f"ready-{slot}"
        proc = self.start("import os,pathlib,time; os.closerange(3, 256); "
                          f"pathlib.Path({str(ready)!r}).touch(); time.sleep(20)", slot)
        deadline = time.monotonic() + 5
        while not ready.exists():
            if proc.poll() is not None or time.monotonic() > deadline:
                self.fail("foreground command did not start")
            time.sleep(.02)
        return proc

    def test_closed_fds_wait_signal_and_reuse(self):
        holder = self.hold("2")
        self.finish(self.start(TARGET, "2"), 75)
        waiter = self.start(TARGET, "2", wait=True)
        with self.assertRaises(subprocess.TimeoutExpired):
            waiter.wait(timeout=.3)
        holder.terminate()
        self.finish(holder, 128 + signal.SIGTERM)
        self.assertEqual(self.finish(waiter), str(self.root / "slot-2"))
        self.finish(self.start("raise SystemExit(37)", "2"), 37)
        self.finish(self.start("import os; os.kill(os.getpid(), 9)", "2"), 137)
        self.finish(self.start(TARGET, "2"))

    def test_worktree_pin_and_auto(self):
        checkout = TOOL.parents[1]
        slot = Path(self.finish(self.start(TARGET, cwd=checkout)))
        self.assertEqual(slot, Path(self.finish(self.start(TARGET, cwd=TOOL.parent))))
        self.hold(slot.name[-1])
        self.finish(self.start(TARGET, cwd=checkout), 75)
        self.assertNotEqual(slot, Path(self.finish(self.start(TARGET, "auto"))))
        for number in "1234":
            if number != slot.name[-1]:
                self.hold(number)
        self.finish(self.start(TARGET, "auto"), 75)
        self.finish(self.start(TARGET, "5"), 2)

    def test_daemon_cannot_extend_lease(self):
        done = self.root / "done"
        script = f"""
import pathlib, time
done = pathlib.Path({str(done)!r})
for _ in range(500):
    if done.exists():
        done.unlink()
        break
    time.sleep(.02)
"""
        code = ("import subprocess; print(subprocess.Popen(" + repr([*PYTHON, script]) +
                ", close_fds=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).pid)")
        try:
            pid = int(self.finish(self.start(code, "3")))
            self.finish(self.start(TARGET, "3"))
            os.kill(pid, 0)
        finally:
            done.touch()
            deadline = time.monotonic() + 5
            while done.exists() and time.monotonic() < deadline:
                time.sleep(.02)
            self.assertFalse(done.exists(), "descendant did not acknowledge cleanup")


if __name__ == "__main__":
    unittest.main()
