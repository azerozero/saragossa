"""Exercise the native reader against a synthetic header, without llama.cpp."""

from contextlib import redirect_stdout
import importlib.util
import io
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if importlib.util.find_spec("numpy") is None:
    raise unittest.SkipTest("Olala v4 fixtures require NumPy")

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c
import export_v4 as truth
import fork_export_v4 as fork


# The fake vocabulary encodes the entire prefix as a running sum, the
# last token and the current position. Its argmax always differs from T.
HEADER = r"""
#include <cstdint>
using llama_token = int32_t;
using ggml_backend_dev_t = void *;
struct llama_model {};
struct llama_context { float data[4] = {0, 0, 0, 100000}; };
struct config {
    ggml_backend_dev_t * devices;
    int n_gpu_layers, n_batch, n_ubatch, n_ctx, n_seq_max, n_threads, n_threads_batch;
    bool offload_kqv, op_offload;
};
struct batch { int * ids; int n; };
void llama_backend_init() {}
void llama_backend_free() {}
config llama_model_default_params() { return {}; }
config llama_context_default_params() { return {}; }
llama_model * llama_model_load_from_file(const char *, config p) {
    return p.n_gpu_layers || !p.devices || p.devices[0] ? nullptr : new llama_model;
}
void llama_model_free(llama_model * p) { delete p; }
int llama_model_get_vocab(llama_model *) { return 4; }
int llama_vocab_n_tokens(int n) { return n; }
llama_context * llama_init_from_model(llama_model *, config p) {
    return p.offload_kqv || p.op_offload || p.n_seq_max != 1 ? nullptr : new llama_context;
}
void llama_free(llama_context * p) { delete p; }
batch llama_batch_get_one(int * ids, int n) { return {ids, n}; }
int llama_decode(llama_context * c, batch b) {
    if (b.n > 512 || b.n <= 0) return 1;
    for (int i = 0; i < b.n; i++) {
        c->data[0] += b.ids[i];
        c->data[1] = b.ids[i];
        c->data[2]++;
    }
    return 0;
}
float * llama_get_logits_ith(llama_context * c, int i) { return i == -1 ? c->data : nullptr; }
"""


class Fork(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run_id = dict(source="llama.cpp", compute_dtype="bf16", manifest_sha256="plan")
        self.enterContext(redirect_stdout(io.StringIO()))

    def test_native_rows_through_judge_reader_and_verified_resume(self):
        def fake_build(_fork, _lib, binary):
            (self.root / "llama.h").write_text(HEADER)
            subprocess.run(["c++", "-std=c++17", "-I", self.root, "-x", "c++", "-",
                            "-o", binary], input=fork.READER.encode(), check=True)

        args = SimpleNamespace(corpus=self.root, out=self.root / "fork", truth=self.root,
                               case=None, fork=self.root, lib=None, gguf=self.root / "fake")
        cases = dict(greedy=dict(stratum="v3-greedy", prompt=[1] * 513, forced=[], rows=3),
                     independent=dict(stratum="code-independent", prompt=[1, 2], forced=[2, 0], rows=3))
        m = dict(prompts=cases, vocab=4, prefill=c.PLAIN_LIMIT)
        for name, case in cases.items():
            truth.export_one(args.truth / name, case, "plan", c.PLAIN_LIMIT, 4,
                             lambda *args: (np.array([3., 1., 0., -1.]), 1))
        self.enterContext(patch.object(fork, "manifest", return_value=(m, "plan")))
        self.enterContext(patch.object(fork, "identity", return_value=self.run_id))
        with patch.object(fork, "build_reader", side_effect=fake_build) as compiler:
            fork.export(args)
            self.assertEqual(compiler.call_count, 1)
        for name, case in cases.items():
            ids = case["prompt"] + (case["forced"] or [0, 0])
            path = args.out / name / fork.FORK_FILE
            data, meta = truth.read_logits(path, ids, 3, 4, "bf16", {"source": "llama.cpp"})
            expected = [[sum(ids[:n]), ids[n - 1], n, 100000]
                        for n in range(len(case["prompt"]), len(ids) + 1)]
            self.assertEqual(path.read_bytes(), np.array(expected, dtype="<f4").tobytes())
            np.testing.assert_array_equal(data, expected)
            self.assertEqual(meta["truth_sha256"], c.sha(args.truth / name / truth.TORCH_FILE))
        with patch.object(fork, "build_reader", side_effect=AssertionError):
            fork.export(args)
            path.write_bytes(b"short")
            with self.assertRaisesRegex(ValueError, "wrong size"):
                fork.export(args)
            (args.truth / "greedy/seq.ids").write_bytes(b"1,1,1")
            with self.assertRaisesRegex(ValueError, "invalid token"):
                fork.export(args)

    def test_interrupted_or_nonfinite_reader_does_not_publish(self):
        target = self.root / "case"
        args = target, [1, 2, 0], 2, 4, self.run_id, "fake", "fake"

        def crash(*args, **kwargs):
            kwargs["stdout"].write(b"partial")
            raise subprocess.CalledProcessError(7, "fake")

        def nonfinite(*args, **kwargs):
            kwargs["stdout"].write(np.full(8, np.nan, dtype="<f4").tobytes())

        for writer, error in ((crash, subprocess.CalledProcessError), (nonfinite, ValueError)):
            with patch.object(fork.subprocess, "run", side_effect=writer), self.assertRaises(error):
                fork.export_one(*args)
            self.assertEqual(list(self.root.iterdir()), [])
        for ids in ([0], [1, 2, 4], [1, 2, True]):
            with self.assertRaises(ValueError):
                fork.export_one(target, ids, *args[2:])

    def test_changed_gguf_revision_and_sidecar_rejected(self):
        wrong = self.root / "wrong.gguf"
        wrong.write_bytes(b"wrong")
        with patch.object(subprocess, "check_output", return_value=fork.FORK_REVISION), \
                patch.object(subprocess, "run"), self.assertRaisesRegex(ValueError, "GGUF"):
            fork.identity(self.root, self.root, wrong, "key")
        with patch.object(subprocess, "check_output", return_value="other"), \
                self.assertRaisesRegex(ValueError, "revision"):
            fork.identity(self.root, self.root, wrong, "key")

        def write(*args, **kwargs):
            kwargs["stdout"].write(np.zeros(8, dtype="<f4").tobytes())

        args = self.root / "case", [1, 2, 0], 2, 4
        with patch.object(fork.subprocess, "run", side_effect=write):
            fork.export_one(*args, self.run_id, "fake", wrong)
        with self.assertRaisesRegex(ValueError, "manifest_sha256"):
            fork.export_one(*args, dict(self.run_id, manifest_sha256="new"), "fake", wrong)
        with self.assertRaisesRegex(ValueError, "ids_sha256"):
            fork.export_one(args[0], [1, 2, 1], *args[2:], self.run_id, "fake", wrong)


if __name__ == "__main__":
    unittest.main()
