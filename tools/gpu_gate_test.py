"""Exercise the actual Actions gate scripts without runners or a Metal device."""

from itertools import product, takewhile
import os
from pathlib import Path
import subprocess
import tempfile
import textwrap
import unittest

WORKFLOWS = Path(__file__).resolve().parents[1] / ".github/workflows"
GPU = (WORKFLOWS / "gpu-synthetic.yml").read_text()
RUST = (WORKFLOWS / "rust.yml").read_text()
RESULTS = ("success", "failure", "cancelled", "skipped")


def gate(workflow, step):
    body = workflow.split(f"      - name: {step}\n", 1)[1].split("        run: |\n", 1)[1]
    lines = takewhile(lambda line: not line.strip() or line.startswith("          "),
                      body.splitlines(keepends=True))
    return textwrap.dedent("".join(lines))


def execute(script, **env):
    with tempfile.NamedTemporaryFile() as output:
        run = subprocess.run(["bash", "-c", script], capture_output=True, timeout=5,
                             env=dict(os.environ, GITHUB_OUTPUT=output.name, **env))
        return run.returncode == 0, output.read().strip()


class Gate(unittest.TestCase):
    def test_wiring(self):
        self.assertIn("  pull_request:\n  merge_group:\n", RUST)
        self.assertIn("uses: ./.github/workflows/gpu-synthetic.yml", RUST)
        self.assertIn("selected: ${{ needs.changes.outputs.gpu }}", RUST)
        self.assertNotIn("release-plz-", GPU)
        self.assertIn("name: Synthetic-weight GPU tests\n    needs: [gpu-1, gpu-2]\n    if: always()", GPU)
        self.assertIn("FIRST: ${{ needs.gpu-1.result }}", GPU)
        self.assertIn("SECOND: ${{ needs.gpu-2.result }}", GPU)
        self.assertIn("value: ${{ jobs.gpu-synthetic-required.outputs.verified }}", GPU)
        self.assertIn("name: Required checks\n    if: always()\n    needs: [changes, gpu,", RUST)
        self.assertIn("GPU: ${{ needs.gpu.result }}", RUST)
        self.assertIn("VERIFIED: ${{ needs.gpu.outputs.verified }}", RUST)

    def test_shard_dispatch(self):
        # Exercise only the array selection, stopping before any Cargo command.
        batches = GPU.split("          tests_1=(\n")[1:]
        self.assertEqual(len(batches), 2)
        # Sizes follow the workflow lists; only require balanced, disjoint shards.
        for batch in batches:
            arrays, dispatch = batch.split('          if [[ "$SHARD" == 1 ]]; then', 1)
            dispatch = 'if [[ "$SHARD" == 1 ]]; then' + dispatch.split("          fi\n", 1)[0] + "fi\n"
            script = "set -eu\ntests_1=(\n" + arrays + dispatch + 'printf "%s\\n" "${tests[@]}"'
            sizes, selected = [], []
            for shard in ("1", "2"):
                paths = subprocess.check_output(["bash", "-c", script], text=True, timeout=5,
                                                env=dict(os.environ, SHARD=shard)).splitlines()
                self.assertTrue(paths)
                sizes.append(len(paths))
                selected.extend(paths)
            self.assertLessEqual(abs(sizes[0] - sizes[1]), 1)
            self.assertEqual(len(set(selected)), len(selected))

    def test_both_shards(self):
        script = gate(GPU, "Require both GPU shards")
        for event, selected, needed in (("pull_request", "true", "success"),
                                         ("pull_request", "false", "skipped"),
                                         ("pull_request", "", None),
                                         ("merge_group", "", "success"),
                                         ("schedule", "", "success"),
                                         ("workflow_dispatch", "", "success")):
            for first, second in product(RESULTS, repeat=2):
                with self.subTest(event=event, selected=selected, first=first, second=second):
                    expected = first == second == needed
                    ok, value = execute(script, EVENT=event, SELECTED=selected,
                                        FIRST=first, SECOND=second)
                    self.assertEqual(ok, expected)
                    self.assertEqual(value, b"verified=true" if expected else b"")

    def test_required_check(self):
        script = gate(RUST, "Check required jobs")
        env = dict(CHANGES="success", RESULTS="success skipped", BENCH="false", LOCKS="skipped")
        for event in ("pull_request", "merge_group"):
            for gpu, verified in product(RESULTS, ("true", "")):
                with self.subTest(event=event, gpu=gpu, verified=verified):
                    ok, _ = execute(script, EVENT=event, GPU=gpu, VERIFIED=verified, **env)
                    self.assertEqual(ok, gpu == "success" and verified == "true")
        for cause in (dict(CHANGES="skipped"), dict(BENCH="true"),
                      dict(RESULTS="success failure"), dict(RESULTS="cancelled")):
            ok, _ = execute(script, EVENT="pull_request", GPU="success", VERIFIED="true",
                            **dict(env, **cause))
            self.assertFalse(ok)
        for event in ("push", "workflow_dispatch"):
            self.assertTrue(execute(script, EVENT=event, GPU="skipped", VERIFIED="", **env)[0])


if __name__ == "__main__":
    unittest.main()
