"""Export the Olala llama.cpp fork's full BF16 GGUF control for judge_v4 --fork.

    fork_export_v4.py CORPUS T FORK [--case NAME ...]

The old llama-server goldens store only top-20 log probabilities. Compile
against the fork's own llama.h (including its Olala-specific ABI), feed the
verified integer IDs directly to llama_decode, and dump raw, unscaled f32
logits. Use a fresh CPU context per case and no tokenizer, sampler or EOS stop.
"""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (MODEL, digest, encoded, ids_bytes, manifest, require, seal, sha,
                    unseal, validate_ids)
from export_v4 import read_logits, read_shard


FORK_FILE = "fork-tf-logits.f32"
FORK_REVISION = "55c22dca0c987f247c21b427c3b3a09e1a28187f"
GGUF = MODEL.parent / "gguf/Olala-v1.0-mini-7A1B-bf16.gguf"
GGUF_SHA = "b266da8e292fb502b161ef0af413242f40c3d5736ebbcb5153fbf9c16bef5747"

# Embedded so the v4 protocol fingerprints the native reader as well.
# stdin: prompt length + scored rows - 1 little-endian i32 IDs.
# stdout: scored rows x vocabulary little-endian f32, no header.
READER = r"""
#include "llama.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

int main(int argc, char ** argv) {
    static_assert(sizeof(float) == 4 && sizeof(llama_token) == 4);
    if (argc != 5) return 1;
    const int prompt = std::atoi(argv[2]), rows = std::atoi(argv[3]), vocab = std::atoi(argv[4]);
    if (prompt < 2 || prompt > 32768 || rows < 1 || rows > 32769 - prompt || vocab < 2) return 2;
    std::vector<llama_token> ids(prompt + rows - 1);
    if (std::fread(ids.data(), sizeof(llama_token), ids.size(), stdin) != ids.size()
        || std::fgetc(stdin) != EOF) return 3;
    for (auto id : ids) if (id < 0 || id >= vocab) return 4;

    llama_backend_init();
    std::atexit(llama_backend_free);
    auto params = llama_model_default_params();
    ggml_backend_dev_t devices[] = {nullptr};
    params.devices = devices;
    params.n_gpu_layers = 0;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], params), llama_model_free);
    if (!model || llama_vocab_n_tokens(llama_model_get_vocab(model.get())) != vocab) return 5;
    constexpr int batch = 512;
    auto options = llama_context_default_params();
    options.n_ctx = std::max(batch, prompt + rows - 1);
    options.n_seq_max = 1;
    options.n_batch = options.n_ubatch = batch;
    options.n_threads = options.n_threads_batch = 4;
    options.offload_kqv = options.op_offload = false;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
        llama_init_from_model(model.get(), options), llama_free);
    if (!ctx) return 6;

    // get_one tracks sequence 0 positions and requests only the final
    // token's logits. Row zero follows the last prompt token.
    for (int pos = 0; pos < prompt + rows - 1;) {
        const int n = pos < prompt ? std::min(batch, prompt - pos) : 1;
        if (llama_decode(ctx.get(), llama_batch_get_one(ids.data() + pos, n)) != 0) return 7;
        pos += n;
        if (pos < prompt) continue;
        const float * logits = llama_get_logits_ith(ctx.get(), -1);
        if (!logits || std::fwrite(logits, sizeof(float), vocab, stdout) != size_t(vocab)) return 8;
    }
    return std::fflush(stdout) == 0 ? 0 : 9;
}
"""


def build_reader(fork, lib, binary):
    subprocess.run(["c++", "-std=c++17", "-O2", "-I", fork / "include",
                    "-I", fork / "ggml/include", "-x", "c++", "-", "-L", lib,
                    "-lllama", f"-Wl,-rpath,{lib}", "-o", binary],
                   input=READER.encode(), check=True)


def identity(fork, lib, gguf, key):
    require(sys.byteorder == "little", "reader requires a little-endian host")
    revision = subprocess.check_output(["git", "-C", fork, "rev-parse", "HEAD"], text=True).strip()
    require(revision == FORK_REVISION, "wrong llama.cpp fork revision")
    subprocess.run(["git", "-C", fork, "diff", "--quiet", "HEAD", "--", "include", "src", "ggml"],
                   check=True)
    require(sha(gguf) == GGUF_SHA, "wrong Olala bf16 GGUF")
    suffix = "dylib" if sys.platform == "darwin" else "so"
    libraries = [lib / f"libllama.{suffix}", *sorted(lib.glob(f"libggml*.{suffix}"))]
    return dict(source="llama.cpp", compute_dtype="bf16", manifest_sha256=key,
                gguf_sha256=GGUF_SHA, fork_revision=revision, reader_sha256=digest(READER.encode()),
                libraries={p.name: sha(p) for p in libraries}, threads=4, batch=512, gpu_layers=0)


def export_one(folder, ids, rows, vocab, run, binary, gguf):
    validate_ids(ids, len(ids), vocab)
    prompt = len(ids) - rows + 1
    require(2 <= prompt <= len(ids) <= 32768, "invalid fork sequence")
    if folder.exists() or folder.is_symlink():
        read_logits(folder / FORK_FILE, ids, rows, vocab, "bf16", run)
        return "verified"
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix=".partial-") as tmp:
        stage = Path(tmp)
        path = stage / FORK_FILE
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("OLALA_", "GGML_", "LLAMA_", "DYLD_", "LD_"))}
        with path.open("xb") as f:
            subprocess.run([binary, gguf, str(prompt), str(rows), str(vocab)], env=env,
                           input=np.asarray(ids, dtype="<i4").tobytes(), stdout=f, check=True)
            os.fsync(f.fileno())
        meta = dict(run, ids_sha256=digest(ids_bytes(ids)), ids_len=len(ids), rows=rows,
                    vocab=vocab, sha256=sha(path))
        (stage / (FORK_FILE + ".json")).write_bytes(encoded(meta))
        read_logits(path, ids, rows, vocab, "bf16", run)
        stage.rename(folder)
    return "exported"


def export(args):
    m, key = manifest(args.corpus)
    names = args.case or sorted(m["prompts"])
    require(set(names) <= m["prompts"].keys(), "unknown case")
    fork = args.fork.resolve()
    lib = (args.lib or fork / "build/bin").resolve()
    run = identity(fork, lib, args.gguf, key)
    if not args.out.exists():
        args.out.mkdir(parents=True)
        seal(args.out / "run.json", run)
    require(encoded(unseal(args.out / "run.json")) == encoded(run), "wrong fork run identity")
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / "read-logits"
        for name in names:
            start = time.monotonic()
            case = m["prompts"][name]
            ids, _, meta = read_shard(args.truth / name, case, key, m["prefill"], m["vocab"])
            folder = args.out / name
            if not folder.exists() and not binary.exists():
                build_reader(fork, lib, binary)
            result = export_one(folder, ids, case["rows"], m["vocab"],
                                dict(run, truth_sha256=meta["sha256"]), binary, args.gguf)
            print(name, result, round(time.monotonic() - start, 2), "s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus", "truth", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--fork", type=Path, default=MODEL.parent / "llama.cpp-olala")
    parser.add_argument("--lib", type=Path, help="fork shared library directory (default build/bin)")
    parser.add_argument("--gguf", type=Path, default=GGUF)
    parser.add_argument("--case", action="append", help="limit to named shards for qualification")
    export(parser.parse_args())


if __name__ == "__main__":
    main()
