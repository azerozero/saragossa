"""Run the recording wrapper against a private gpulock, fake load and fake Instruments."""

import json
import os
from pathlib import Path
import plistlib
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest


class WrapperTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for name in ("metal_trace.sh", "metal_trace_record.py", "metal_trace_export.py", "perf_io.py",
                     "gpulock.py"):
            shutil.copy(Path(__file__).with_name(name), self.root)
        self.lock = self.root / "test.lock"
        self.env = {"PATH": f"{self.root}:{os.environ['PATH']}", "GPU_LOCK": str(self.lock),
                    "SARAGOSSA_TEST": "a = b", "SARAGOSSA_OTHER": "line\nbreak"}
        # Run both real load checks with deterministic getloadavg results.
        self.script("python3", '''
import os, sys
args = sys.argv[1:]
if args[2] == "-c":
    key = "AFTER" if "GPU_LOCK_HELD" in os.environ else "BEFORE"
    args[3] = "import os; os.getloadavg = lambda: (" + os.getenv(key, "0") + ",)\\n" + args[3]
os.execv(sys.executable, [sys.executable, *args])
''')
        self.script("sensors.py", '''
def power_state():
    return dict(errors=[], on_ac=True, low_power=False)

def validate_power(power):
    assert power["on_ac"]
''')
        self.script("sysctl", 'print("synthetic-boot")')
        self.script("xcode-select", 'from pathlib import Path; print(Path.cwd() / "Developer")')
        self.script("xcrun", '''
import os, signal, subprocess, sys, time
from pathlib import Path
args = sys.argv[1:]
assert args[0] == "xctrace"
if args[1] == "list":
    print(os.getenv("TEMPLATE", "Metal System Trace"))
elif args[1] == "export":
    Path(args[args.index("--output") + 1]).write_text("<trace-toc/>")
else:
    assert args[1] == "record"
    Path("recorded").touch()
    template = args[args.index("--template") + 1]
    if template != "Metal System Trace":
        Path("template-path").write_text(template)
        Path("template-used").write_bytes(Path(template).read_bytes())
    assert args[args.index("--target-stdout") + 1] == "-"
    assert args[args.index("--time-limit") + 1] == "12ms"
    assert args[args.index("--output") + 1] == "out dir"
    env = dict(args[i+1].split("=", 1) for i, arg in enumerate(args) if arg == "--env")
    assert set(env) == {"GPU_LOCK_HELD", "SARAGOSSA_TEST", "SARAGOSSA_OTHER"}
    cmd = args[args.index("--launch") + 2:]
    if os.getenv("DETACH"):
        if os.getenv("INTERRUPT"):
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
        # A separate parent reaps the detached target, including on Linux CI.
        code = "import subprocess,sys; sys.exit(subprocess.call(sys.argv[1:], start_new_session=True))"
        subprocess.Popen([sys.executable, "-c", code, *cmd], env=env, start_new_session=True)
        for _ in range(500):
            if Path("pid").exists():
                break
            time.sleep(0.01)
        else:
            sys.exit("target did not start")
        if os.getenv("INTERRUPT"):
            time.sleep(15)
        sys.exit(17)
    sys.exit(subprocess.call(cmd, env=env))
''')
        self.script("target", '''
import json, os, signal, sys, time
from pathlib import Path
print(json.dumps([sys.argv[1:], os.environ["GPU_LOCK_HELD"], os.environ["SARAGOSSA_TEST"],
                  os.environ["SARAGOSSA_OTHER"]]), flush=True)
if sys.argv[1] == "detach":
    def stopped(*_):
        if Path(os.environ["GPU_LOCK_HELD"]).is_dir():
            Path("held_during_cleanup").touch()
    signal.signal(signal.SIGTERM, stopped)
    Path("pid").write_text(str(os.getpid()))
    time.sleep(15)
''')

    def script(self, name, source):
        path = self.root / name
        path.write_text(f"#!{sys.executable}\n" + source)
        path.chmod(0o700)

    def journal(self):
        path = self.root / "test.lock.log.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def invoke(self, *args, **env):
        return subprocess.run(["bash", "metal_trace.sh", *args], env={**self.env, **env},
                              cwd=self.root, capture_output=True, text=True, timeout=12)

    def record(self, *args, **env):
        return self.invoke("record", "--output", "out dir", "--time-limit", "12ms",
                           "--timeout", "8", "--", str(self.root / "target"), *args, **env)

    def test_refusals_before_and_after_queueing(self):
        for env in [{"GPU_LOCK_HELD": ""}, {"BEFORE": "2"}, {"TEMPLATE": "Metal System Trace Extra"}]:
            self.assertNotEqual(self.record("test", **env).returncode, 0)
            self.assertEqual(self.journal(), [])
        self.assertNotEqual(self.record("test", AFTER="2.01").returncode, 0)
        self.assertEqual(self.journal()[-1]["event"], "release")
        self.assertFalse((self.root / "recorded").exists())

    def test_missing_ticket_names_both_recording_entry_points(self):
        result = subprocess.run(
            [sys.executable, "-I", "-B", "metal_trace_record.py", "--record",
             "Metal System Trace", "1s", "out", "unused"],
            cwd=self.root, env=dict(self.env, GPU_LOCK_HELD="fake"), capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("tools/metal_trace.sh", result.stderr)
        self.assertIn("cargo xtask profile --metal", result.stderr)
        self.assertFalse((self.root / "recorded").exists())

    def test_argv_environment_and_stdout(self):
        args = ["a b", "", "a'b", "$(exit 8)", "*"]
        result = self.record(*args)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), [args, str(self.lock.resolve()), "a = b", "line\nbreak"])
        row = self.journal()[0]
        self.assertEqual((row["owner"], row["prio"]), ("metal-trace", 15))
        self.assertNotIn("a = b", json.dumps(row["cmd"]))
        self.assertFalse((self.root / "template-path").exists())

    def timeline(self, option="--shader-timeline", *options):
        return self.invoke("record", option, *options, "--output", "out dir", "--time-limit", "12ms",
                           "--", str(self.root / "target"), "test")

    def test_shader_timeline_uses_a_private_copy_under_lock(self):
        source = (self.root / "Applications/Instruments.app/Contents/Packages"
                  / "GPU.instrdst/Contents/Templates/Metal System Trace.tracetemplate")
        source.parent.mkdir(parents=True)
        uid = plistlib.UID
        # Both options point to the same false object in the archive.
        original = {"$top": {"templateRunCommand": uid(0)}, "$objects": [
            {"_recordingControlState": uid(1)}, {"state": uid(2), "switchAttributes": uid(3)},
            {"NS.keys": [uid(4), uid(5)], "NS.objects": [uid(6), uid(6)]},
            {"NS.keys": [uid(4)], "NS.objects": [uid(6)]},
            "shaderprofiler", "other", False]}
        source.write_bytes(plistlib.dumps(original, fmt=plistlib.FMT_BINARY))
        result = self.timeline("--shader-timeline", "--owner", "astra-vis", "--prio", "25")
        self.assertEqual(result.returncode, 0, result.stderr)
        row = self.journal()[0]
        self.assertEqual((row["owner"], row["prio"]), ("astra-vis", 25))
        self.assertEqual(plistlib.loads(source.read_bytes()), original)
        objects = plistlib.loads((self.root / "template-used").read_bytes())["$objects"]
        for i in (2, 3):
            self.assertIs(objects[objects[i]["NS.objects"][0].data], True)
        self.assertIs(objects[objects[2]["NS.objects"][1].data], False)
        self.assertFalse(Path((self.root / "template-path").read_text()).exists())
        self.assertEqual(self.journal()[-1]["event"], "release")

    def test_shader_timeline_fails_closed_or_uses_a_saved_template(self):
        result = self.timeline()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--shader-timeline=FILE.tracetemplate", result.stderr)
        self.assertFalse((self.root / "recorded").exists())
        self.assertEqual(self.journal()[-1]["event"], "release")
        path = self.root / "Saved Metal.tracetemplate"
        option = f"--shader-timeline={path}"
        self.assertNotEqual(self.timeline(option).returncode, 0)
        self.assertFalse((self.root / "recorded").exists())
        path.write_bytes(b"saved")
        result = self.timeline(option)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.root / "template-used").read_bytes(), b"saved")

    def test_queue_timeout(self):
        self.lock.mkdir()
        result = self.invoke("record", "--output", "out dir", "--timeout", "1", "--", "unused")
        self.assertEqual(result.returncode, 124, result.stderr)
        self.assertEqual(self.journal()[-1]["event"], "timeout")
        self.assertFalse((self.root / "recorded").exists())

    def assert_cleaned(self):
        self.assertTrue((self.root / "held_during_cleanup").exists())
        self.assertEqual(self.journal()[-1]["event"], "release")
        self.assertFalse(self.lock.exists())
        with self.assertRaises(ProcessLookupError):
            os.killpg(int((self.root / "pid").read_text()), 0)

    def test_second_interrupt_still_cleans_detached_group(self):
        cmd = ["bash", "metal_trace.sh", "record", "--output", "out dir", "--time-limit", "12ms",
               "--", str(self.root / "target"), "detach"]
        with subprocess.Popen(cmd, cwd=self.root, env=dict(self.env, DETACH="1", INTERRUPT="1"),
                              stdout=subprocess.DEVNULL, stderr=subprocess.PIPE) as lock:
            for _ in range(500):
                if (self.root / "pid").exists() or lock.poll() is not None:
                    break
                time.sleep(0.01)
            self.assertTrue((self.root / "pid").exists())
            lock.send_signal(signal.SIGTERM)
            time.sleep(0.15)
            lock.send_signal(signal.SIGTERM)
            _, errors = lock.communicate(timeout=10)
            self.assertEqual(lock.returncode, 137, errors)
        self.assert_cleaned()

    def test_detached_target_dies_before_release_and_error_propagates(self):
        result = self.record("detach", DETACH="1")
        self.assertEqual(result.returncode, 17, result.stderr)
        self.assert_cleaned()

    def test_export_under_lock(self):
        result = self.invoke("export", "test.trace", "export", GPU_LOCK_HELD="already held")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((self.root / "export/summary.json").exists())
        self.assertEqual(self.journal(), [])


class StopTests(unittest.TestCase):
    # Linux keeps zombies signalable, so only macOS reaches the EPERM path.
    @unittest.skipUnless(sys.platform == "darwin", "macOS EPERM semantics")
    def test_unreaped_group_counts_as_stopped(self):
        # macOS answers EPERM to killpg on a group holding only zombies.
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import metal_trace_record

        child = subprocess.Popen([sys.executable, "-c", "pass"], start_new_session=True)
        try:
            time.sleep(0.3)  # Exit without being reaped.
            with tempfile.TemporaryDirectory() as folder:
                ticket = Path(folder, "ticket")
                ticket.write_text(str(child.pid))
                self.assertTrue(metal_trace_record.stop(ticket))
        finally:
            child.wait()


if __name__ == "__main__":
    unittest.main()
