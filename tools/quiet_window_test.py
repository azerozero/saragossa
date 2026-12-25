"""Quiet-window checks with private locks, fake sensors and no Metal work."""

from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import quiet_window as window  # noqa: E402


class QuietWindow(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.lock = self.root / "gpu.lock"
        self.state = window.gpulock.quiet_path(self.lock)
        self.marker = self.root / "PAUSE"
        self.env = dict(os.environ, GPU_LOCK=str(self.lock))

    def test_hold_and_restore(self):
        def run(script, *args, expected=0):
            proc = subprocess.run([sys.executable, "-I", "-B", script, *args], env=self.env,
                                  text=True, capture_output=True, timeout=12)
            self.assertEqual(proc.returncode, expected, proc.stderr)
            return proc.stdout

        tool = window.__file__
        lock = window.gpulock.__file__
        cpu = ["run", "--class", "cpu", "--allow-battery", "--timeout", "0.2", "--", "/usr/bin/true"]
        old = self.root / "old" / "PAUSE"
        old.parent.mkdir()
        old.write_text("manual pause")
        run(tool, "--pause", self.marker, "--pause", old)
        marker = next(p for p in self.root.glob("PAUSE.quiet.*") if p.is_file())
        self.assertFalse(self.marker.exists())
        self.assertTrue(marker.exists() and self.state.exists())
        self.assertIn("quiet", json.loads(run(lock, "status")))
        self.assertIn("creator PID", run(tool, "--report"))
        run(tool, "--pause", self.marker, expected=1)
        run(lock, *cpu, expected=124)
        run(lock, "run", "--class", "speed", "--allow-battery", "--", "/usr/bin/true")
        run(tool, "--restore")
        run(tool, "--restore")
        self.assertFalse(marker.exists() or self.state.exists())
        self.assertEqual(old.read_text(), "manual pause")
        run(lock, *cpu)

    def test_replaced_and_edited_markers_survive(self):
        other = self.root / "other" / "PAUSE"
        other.parent.mkdir()
        window.prepare(self.state, [self.marker, other])
        first = next(p for p in self.root.glob("PAUSE.quiet.*") if p.is_file())
        second = next(p for p in other.parent.glob("PAUSE.quiet.*") if p.is_file())
        first.write_text("keep")
        second.unlink()
        second.symlink_to(first)
        self.marker.write_text("operator")
        window.restore(self.state)
        self.assertTrue(second.is_symlink())
        self.assertEqual(first.read_text(), "keep")
        self.assertEqual(self.marker.read_text(), "operator")

    def test_replacement_before_and_during_restore_or_rollback(self):
        other = self.root / "other" / "PAUSE"
        other.parent.mkdir()
        link, rename = os.link, os.rename
        for rollback in (False, True):
            for late in (False, True):
                with self.subTest(rollback=rollback, late=late):
                    replacement = self.root / "replacement"
                    seen = []

                    def replace():
                        marker = next(p for p in self.root.glob("PAUSE.quiet.*") if p.is_file())
                        replacement.write_bytes(b"manual" if late else marker.read_bytes())
                        seen.append((marker, replacement.stat(), replacement.read_bytes()))
                        replacement.replace(marker)
                        self.marker.write_text("operator pause")

                    def capture(src, dst):
                        if late and src.parent == self.root:
                            replace()
                        rename(src, dst)
                        self.assertTrue(any(src.parent.glob("PAUSE.quiet.*")))

                    def publish(src, dst, **kw):
                        if dst.parent == other.parent and dst.name.startswith("PAUSE.quiet."):
                            if not late:
                                replace()
                            raise FileExistsError("injected partial publication")
                        return link(src, dst, **kw)

                    with patch.object(os, "rename", side_effect=capture), \
                            patch.object(os, "link", side_effect=publish):
                        if rollback:
                            with self.assertRaises(FileExistsError):
                                window.prepare(self.state, [self.marker, other])
                        else:
                            window.prepare(self.state, [self.marker])
                            if not late:
                                replace()
                            window.restore(self.state)
                    self.assertFalse(self.state.exists())
                    self.assertEqual(self.marker.read_text(), "operator pause")
                    [(marker, info, data)] = seen
                    self.assertTrue(os.path.samestat(marker.stat(), info))
                    self.assertEqual(marker.read_bytes(), data)
                    marker.unlink()
                    self.marker.unlink()

    def test_partial_prepare_rolls_back(self):
        other = self.root / "other" / "PAUSE"
        other.parent.mkdir()
        publish = window.publish

        def race(path, data):
            if path.parent.parent == other.parent:
                self.marker.write_text("concurrent pause")
                raise OSError("injected failure")
            publish(path, data)

        with patch.object(window, "publish", side_effect=race), self.assertRaises(OSError):
            window.prepare(self.state, [self.marker, other])
        self.assertFalse(self.state.exists() or list(self.root.rglob("PAUSE.quiet.*")))
        self.assertEqual(self.marker.read_text(), "concurrent pause")

    def test_unknown_state_is_preserved(self):
        for value in (b"{", b"[]", b'{"version":2}', b'{"id":"foreign"}'):
            self.state.write_bytes(value)
            with self.assertRaisesRegex(ValueError, "kept intact"):
                window.restore(self.state)
            self.assertEqual(self.state.read_bytes(), value)
        self.state.unlink()
        self.state.symlink_to(self.marker)
        with self.assertRaisesRegex(ValueError, "kept intact"):
            window.restore(self.state)
        self.assertTrue(self.state.is_symlink())

    def test_report_only(self):
        raw = ("1 0 0 launchd\n2 1 75,2 /bin/rustc\n3 1 1 /Firefox.app/firefox\n"
               f"{os.getpid()} 1 99 quiet_window\n4 {os.getpid()} 100 ps\n")
        with patch.object(window.os, "getloadavg", return_value=(2, 1, 0)), \
                patch.object(window, "probe", side_effect=[raw, "23"]), \
                redirect_stdout(io.StringIO()) as output:
            window.report(self.lock, [self.root])
        report = output.getvalue()
        for message in ("wait for load1", "75.2%", "rustc", "Firefox running", "23 indexed items"):
            self.assertIn(message, report)
        self.assertNotIn("100.0%", report)
        self.assertFalse(self.state.exists())


if __name__ == "__main__":
    unittest.main()
