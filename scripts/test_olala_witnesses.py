"""CPU checks for complete and fail-closed Olala fingerprint comparisons."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class WitnessComparison(unittest.TestCase):
    def compare(self, before, after, *options):
        with tempfile.TemporaryDirectory() as root:
            logs = [Path(root) / name for name in ("before", "after")]
            for log, rows in zip(logs, (before, after)):
                log.write_text("\n".join(rows))
            return subprocess.run(
                [sys.executable, "-I", "-B", Path(__file__).with_name("compare_olala_witnesses.py"),
                 *options, *logs],
                capture_output=True, text=True, check=False,
            ).returncode

    def check_rows(self, rows, *options):
        self.assertEqual(self.compare(rows, rows[::-1], *options), 0)
        for invalid in (
            rows[1:], rows + rows[:1], rows + [" ".join(rows[0].split()[:-1])],
            [rows[0].replace("0" * 16, "2" * 16), *rows[1:]],
            [rows[0].replace("1" * 16, "3" * 16), *rows[1:]],
        ):
            with self.subTest(invalid=invalid[0]):
                self.assertNotEqual(self.compare(rows, invalid, *options), 0)
        self.assertNotEqual(self.compare([], rows, *options), 0)

    def test_synthetic(self):
        rows = [
            f"test ... olala-witness {arm} {mode} {'0' * 16} {'1' * 16}"
            for arm in ("exact", "E", "Xp", "v4-X", "u4", "u8")
            for mode in ("Exact", "Upstream")
        ]
        self.check_rows(rows)

    def test_packed(self):
        for bits in ("u4", "u8"):
            rows = [
                f"olala-quant {bits} {arm} {'0' * 16} {'1' * 16}"
                for arm in ("exact", "packed")
            ]
            self.check_rows(rows, "--quant", bits)
            other = "u8" if bits == "u4" else "u4"
            self.assertNotEqual(self.compare(rows, rows, "--quant", other), 0)


if __name__ == "__main__":
    unittest.main()
