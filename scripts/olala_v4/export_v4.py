"""Export one atomic, restartable teacher-forcing shard per prompt.

    export_v4.py CORPUS T
    export_v4.py CORPUS UPSTREAM_BF16 --truth T

Row zero predicts the first continuation token. Continue for the registered
number of positions even at EOS. Only T chooses greedy tokens.
"""

import argparse
from contextlib import contextmanager, nullcontext
import inspect
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CONTEXT, MODEL, PINS, PLAIN_LIMIT, QUERY_BLOCK, REVISION, TORCH_THREADS,
                    VERSIONS, checked, digest, encoded, ids_bytes, manifest, parse, require,
                    sha, torch_prefill, validate_ids, verify_model)

TORCH_FILE = "torch-tf-logits.f32"
MAX_EAGER_PROBE = 8192
ENV = {
    "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
    "CUDA_VISIBLE_DEVICES": "", "NVIDIA_TF32_OVERRIDE": "0",
    "OLALA_TORCH_MAMBA3": "1", "OLALA_TORCH_MOE": "1", "OLALA_ATTN_IMPL": "eager",
    "OLALA_MAMBA3_VARLEN": "1",
}


def blocked_attention(query, key, value, *, causal, window_size, softcap, softmax_scale):
    """Pinned eager_attention_forward for one dense, uncached Olala prompt."""
    import torch

    batch, n, heads, dim = query.shape
    require(batch == 1 and QUERY_BLOCK <= n <= CONTEXT and key.shape == value.shape and
            key.shape[:2] == (batch, n) and key.size(3) == dim and heads % key.size(2) == 0
            and causal and window_size == (CONTEXT, 0) and softcap > 0 and softmax_scale == 1 / dim,
            "unexpected eager attention contract")
    # The V mixer already applied token shift, position scaling and its
    # explicit bf16 casts. Expand GQA just once, as in the pinned function.
    q = query.transpose(1, 2).float()
    repeats = heads // key.size(2)
    k = key.transpose(1, 2).float().repeat_interleave(repeats, dim=1).transpose(2, 3)
    v = value.transpose(1, 2).float().repeat_interleave(repeats, dim=1)
    result = torch.empty_like(query, memory_format=torch.contiguous_format)
    positions = torch.arange(n, device=q.device)
    for pos in range(0, n, QUERY_BLOCK):
        # A 31,745-token prompt ends in a singleton. Overlap the last
        # block to keep both products on the matrix path even there.
        end = min(pos + QUERY_BLOCK, n)
        start = end - QUERY_BLOCK
        scores = torch.matmul(q[:, :, start:end], k) * softmax_scale
        scores = torch.tanh(scores / softcap) * softcap
        # Every key is within the left window. Use absolute query rows:
        # calling upstream on a slice would right-align it at n - block.
        future = positions[None, :] > positions[start:end, None]
        scores.masked_fill_(future, float("-inf"))
        weights = torch.nn.functional.softmax(scores, dim=-1, dtype=torch.float32)
        del scores
        output = torch.matmul(weights, v).transpose(1, 2).contiguous().to(query.dtype)
        result[:, pos:end] = output[:, pos - start:]
        del weights, output
    return result


@contextmanager
def query_blocked(model, tokens):
    """Scope the replacement to one forward in the single-process exporter."""
    module = inspect.getmodule(type(model))
    eager = module.eager_attention_forward
    require(module.ATTN_IMPL == "eager" and inspect.getmodule(eager) is module and
            eager.__name__ == "eager_attention_forward", "unexpected attention implementation")
    calls = 0

    def blocked(query, key, value, **kwargs):
        nonlocal calls
        require(query.size(1) == tokens, "incomplete prompt in attention")
        calls += 1
        return blocked_attention(query, key, value, **kwargs)

    module.eager_attention_forward = blocked
    try:
        yield
        require(calls == model.config.layers_config.count("V") > 0, "missing attention layer")
    finally:
        module.eager_attention_forward = eager


def load_step(model_dir, dtype, *, plain_eager=False):
    os.environ.update(ENV)
    verify_model(model_dir)
    import torch
    import transformers
    import safetensors

    versions = {m.__name__: str(m.__version__) for m in (torch, transformers, safetensors, np)}
    require(versions == VERSIONS, f"unqualified environment: {versions}")
    # Thread count is part of the frozen CPU reduction order and shard identity.
    torch.set_num_threads(TORCH_THREADS)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    require(not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32,
            "TF32 still enabled")
    precision = torch.float32 if dtype == "f32" else torch.bfloat16
    model, info = transformers.AutoModelForCausalLM.from_pretrained(
        str(model_dir), trust_remote_code=True, local_files_only=True, use_safetensors=True,
        dtype=precision, output_loading_info=True,
    )
    require(not any(info.values()), f"incomplete load: {list(k for k in info if info[k])}")
    for obj, name in [(model, "modeling_olala.py"), (model.config, "configuration_olala.py")]:
        require(sha(Path(inspect.getfile(type(obj)))) == PINS[name], f"unexpected imported {name}")
    model.eval()
    require(model.dtype == precision and all(p.device.type == "cpu" for p in model.parameters()),
            "wrong model precision or device")
    return model_step(model, plain_eager=plain_eager)


def model_step(model, *, plain_eager=False):
    import torch

    @torch.inference_mode()
    def step(ids, offset, cache):
        require((cache is None and offset == 0 and len(ids) >= 2) or
                (cache is not None and offset > 0 and len(ids) == 1),
                "expected a fresh prefill or a single cached token")
        require(offset + len(ids) <= CONTEXT and (not plain_eager or len(ids) <= MAX_EAGER_PROBE),
                "prompt exceeds attention budget")
        positions = torch.arange(offset, offset + len(ids), dtype=torch.long, device="cpu")
        block = len(ids) > PLAIN_LIMIT and not plain_eager
        with query_blocked(model, len(ids)) if block else nullcontext():
            out = model(input_ids=torch.tensor([ids], dtype=torch.long, device="cpu"),
                        position_ids=positions[None, :], cache_position=positions,
                        past_key_values=cache, use_cache=True, logits_to_keep=1)
        state = out.past_key_values
        require(state is not None and (cache is None or state is cache) and
                state.past_length == [offset + len(ids)] * model.config.num_hidden_layers,
                f"cache did not advance at {offset}")
        if cache is None:
            for i, kind in enumerate(model.config.layers_config):
                if kind == "M":
                    require(all(s[i] is not None for s in (
                        state.mamba3_angle_states, state.mamba3_ssm_states,
                        state.mamba3_k_states, state.mamba3_v_states)), f"missing Mamba state at {i}")
        return out.logits[0, -1].float().numpy(), state

    return step


def rows_for(step, prompt, forced, rows, bound, vocab):
    """One full prefill produces row zero. Only scored steps consume the cache."""
    require(bound == PLAIN_LIMIT and len(prompt) >= 2 and rows >= 1 and
            (forced is None or len(forced) == rows - 1), "invalid prefill or continuation")
    require(len(prompt) + rows - 1 <= CONTEXT, "sequence exceeds the v4 attention budget")
    logits, cache = step(prompt, 0, None)
    for i in range(rows):
        if i:
            logits, cache = step([token], len(prompt) + i - 1, cache)
        row = np.asarray(logits, dtype="<f4")
        require(row.shape == (vocab,) and np.isfinite(row).all(), f"bad logits at row {i}")
        token = int(row.argmax()) if forced is None or i == rows - 1 else forced[i]
        yield row, token


def read_logits(path, ids, rows, vocab, dtype, expected):
    meta = parse(checked(Path(str(path) + ".json")).read_bytes())
    common = dict(ids_sha256=digest(ids_bytes(ids)), ids_len=len(ids), rows=rows,
                  vocab=vocab, compute_dtype=dtype)
    for key, value in (common | expected).items():
        require(key in meta and encoded(meta[key]) == encoded(value), f"{path}: wrong {key}")
    require(isinstance(meta["source"], str) and meta["source"], f"{path}: missing source")
    require(checked(path).stat().st_size == rows * vocab * 4, f"{path}: wrong size")
    require(sha(path) == meta["sha256"], f"{path}: digest mismatch")
    data = np.memmap(path, mode="r", dtype="<f4", shape=(rows, vocab))
    for start in range(0, rows, 16):
        require(np.isfinite(data[start:start + 16]).all(), f"{path}: non-finite logits")
    return data, meta


def identity(case, manifest_sha, bound, dtype):
    require(bound == PLAIN_LIMIT, "wrong plain eager cutoff")
    meta = dict(source="pytorch", revision=REVISION, tf32=False, versions=VERSIONS,
                prefill_tokens=len(case["prompt"]), manifest_sha256=manifest_sha,
                env=ENV, pins=PINS, compute_dtype=dtype, threads=TORCH_THREADS)
    if len(case["prompt"]) > bound:
        meta["torch_prefill"] = torch_prefill()
    return meta


def read_shard(folder, case, manifest_sha, bound, vocab, truth_ids=None):
    raw = checked(folder / "seq.ids").read_bytes()
    ids = list(map(int, raw.split(b",")))
    prompt, rows = case["prompt"], case["rows"]
    validate_ids(ids, len(prompt) + rows - 1, vocab)
    require(raw == ids_bytes(ids) and ids[:len(prompt)] == prompt, f"{folder}: bad prefix")
    dtype = "f32" if truth_ids is None else "bf16"
    expected = identity(case, manifest_sha, bound, dtype)
    logits, meta = read_logits(folder / TORCH_FILE, ids, rows, vocab, dtype, expected)
    require("tail_chunk" not in meta and ("torch_prefill" in meta) == (len(prompt) > bound),
            f"{folder}: unexpected prefill policy")
    if truth_ids is not None:
        require(ids == truth_ids, f"{folder}: control changed prefixes")
    elif case["stratum"].endswith("greedy"):
        require(ids[len(prompt):] == logits[:-1].argmax(axis=1).tolist(),
                f"{folder}: invalid greedy continuation")
    else:
        require(ids[len(prompt):] == case["forced"], f"{folder}: wrong independent text")
        if "truth_sha256" in case:
            require(meta["sha256"] == case["truth_sha256"], f"{folder}: T differs from calibration")
    return ids, logits, meta


def export_one(folder, case, manifest_sha, bound, vocab, step, truth_ids=None):
    """An interrupted staging directory is never a completed shard."""
    if folder.exists() or folder.is_symlink():
        read_shard(folder, case, manifest_sha, bound, vocab, truth_ids)
        return "verified"
    dtype = "f32" if truth_ids is None else "bf16"
    ids = case["prompt"].copy()
    forced = truth_ids[len(ids):] if truth_ids is not None else case["forced"]
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix=".partial-") as tmp:
        stage = Path(tmp)
        path = stage / TORCH_FILE
        with path.open("xb") as f:
            iterator = rows_for(step, case["prompt"], forced or None, case["rows"], bound, vocab)
            for i, (row, token) in enumerate(iterator):
                f.write(row.tobytes())
                if i < case["rows"] - 1:
                    ids.append(token)
            f.flush()
            os.fsync(f.fileno())
        raw = ids_bytes(ids)
        (stage / "seq.ids").write_bytes(raw)
        meta = identity(case, manifest_sha, bound, dtype)
        meta.update(ids_sha256=digest(raw), ids_len=len(ids), rows=case["rows"], vocab=vocab,
                    sha256=sha(path))
        (stage / (TORCH_FILE + ".json")).write_bytes(encoded(meta))
        read_shard(stage, case, manifest_sha, bound, vocab, truth_ids)
        stage.rename(folder)
    return "exported"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--truth", type=Path, help="replay T prefixes as the upstream bf16 control")
    parser.add_argument("--case", action="append", help="limit to named shards for qualification")
    args = parser.parse_args()
    m, key = manifest(args.corpus)
    args.out.mkdir(parents=True, exist_ok=True)
    names = args.case or sorted(m["prompts"])
    require(set(names) <= m["prompts"].keys(), "unknown case")
    step = None
    for name in names:
        start = time.monotonic()
        target = args.out / name
        case = m["prompts"][name]
        inputs = case, key, m["prefill"], m["vocab"]
        truth = read_shard(args.truth / name, *inputs)[0] if args.truth else None
        if not target.exists() and step is None:
            step = load_step(args.model, "bf16" if args.truth else "f32")
        result = export_one(target, *inputs, step, truth)
        print(name, result, round(time.monotonic() - start, 2), "s", flush=True)


if __name__ == "__main__":
    main()
