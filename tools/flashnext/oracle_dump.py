"""N2 goldens: official transformers layers on the dequantized q4e8 weights.

Each layer is the official `Qwen4ExpTextDecoderLayer` module (sdpa, f32,
eval, no autocast), with experts dequantized to f32 in `Qwen4ExpTextExperts`:
the MoE is not reimplemented. Frozen outputs: layer outputs, router logits and
indices, and the QSA indexer mask and scores. `provenance.json`
holds one entry per golden: its fingerprint, the fingerprints of the weight files
recomputed on disk, the config, the versions and the backend. A given directory
rejects goldens from different origins. The Rust tests recompute the
fingerprints of the opened files before inference.

  --layers: one 8000-token sequence (layers 0-3); its prefixes cover
            lengths 64, 2047-2052 and 3000 (everything is causal).
  --full  : full-model logits on four short prompts.
  --long  : full model on 4096 tokens (sparse QSA beyond 2051):
            routing, indexer scores and masks, logits at one position in 16
            and at the last 64.
  --mtp   : MTP layer (absent from transformers) on the (h_t, tok_{t+1}) pairs
            of the long golden: h_t recomputed by the official layer 47 from
            `qsa_input.47`, fc input transcribed from `graph_mtp` (llama.cpp),
            norms and official QSA + MoE layer (`mtp.*` weights), official head mixer,
            logits at the `long_positions` positions.

Usage:
  python -I tools/flashnext/oracle_dump.py --selftest
  python -I tools/flashnext/oracle_dump.py --layers <q4e8> <tokenizer.json> <text> <output>
  python -I tools/flashnext/oracle_dump.py --full   <q4e8> <tokenizer.json> <output>
  python -I tools/flashnext/oracle_dump.py --long   <q4e8> <tokenizer.json> <text> <output>
  python -I tools/flashnext/oracle_dump.py --mtp    <q4e8> <output containing long.safetensors>
"""

import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

import oracle_common as C  # noqa: E402

PROMPTS = [
    "Le moteur saragossa exécute les modèles Qwen sur Apple Silicon.",
    "def fibonacci(n):\n    if n < 2:\n        return n\n    return",
    "The quick brown fox jumps over the lazy dog. The quick brown fox",
    '{"name": "get_weather", "arguments": {"city": "Lyon", "date": "2026-11-06"}}',
]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def weight_files(qdir):
    """Files actually read by the oracles: indexed shards, MTP, `ngram/meta.json`
    and the table it points to (not an assumed name)."""
    qdir = Path(qdir)
    index = json.loads((qdir / "model.safetensors.index.json").read_text())
    names = sorted(set(index["weight_map"].values()))
    if (qdir / "mtp.safetensors").exists():
        names.append("mtp.safetensors")
    meta = json.loads((qdir / "ngram" / "meta.json").read_text())
    names += ["ngram/meta.json", C.ngram_table(meta)]
    return names


def environment():
    return {
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "attn_implementation": "sdpa",
        "dtype": "float32",
        "mode": "eval, no_grad, no autocast",
    }


COMPAT_KEYS = ("weights", "config_sha256", "transformers", "torch", "attn_implementation", "dtype")


def source_entry(qdir):
    """Origin of a golden: fingerprints of the weight files **recomputed on
    disk** (checked against the manifest), config and environment."""
    qdir = Path(qdir)
    manifest = {f["name"]: f["sha256"] for f in json.loads((qdir / "convert_manifest.json").read_text())["files"]}
    weights = {}
    for name in weight_files(qdir):
        weights[name] = sha256(qdir / name)
        # `ngram/meta.json` is absent from the converter manifest; every other weight is listed there.
        if name == "ngram/meta.json":
            continue
        if manifest.get(name) != weights[name]:
            raise SystemExit(f"{name}: sha disque {weights[name]} ≠ manifeste {manifest.get(name)}")
    return {"weights_dir": str(qdir), "weights": weights, "config_sha256": sha256(qdir / "config.json"),
            **environment()}


def load_provenance(path):
    prov = json.loads(path.read_text()) if path.exists() else {"goldens": {}}
    if "goldens" not in prov:
        raise SystemExit(f"{path}: unknown provenance format, recreate the directory")
    return prov


def check_compatible(out, golden_file, source):
    """Refuse, **before any write**, a golden from a different origin than those in the directory."""
    for other, existing in load_provenance(out / "provenance.json")["goldens"].items():
        if other == golden_file:
            continue
        for key in COMPAT_KEYS:
            if existing.get(key) != source.get(key):
                raise SystemExit(f"{out}: {golden_file} and {other} differ on {key}; a separate directory is required")


def publish(out, golden_file, tmp, source, run):
    """Publish a golden written in `tmp`. The golden and the provenance are prepared as
    `.tmp` files and verified; the old golden is set aside, then the new one and the
    provenance are renamed, provenance last. On failure the old state
    is restored: a published golden always has a consistent provenance."""
    prov_path, golden = out / "provenance.json", out / golden_file
    prov_tmp, old = out / "provenance.json.tmp", out / (golden_file + ".old")
    try:
        check_compatible(out, golden_file, source)
        prov = load_provenance(prov_path)
        prov["goldens"][golden_file] = {**source, "sha256": sha256(tmp), "run": run}
        prov_tmp.write_bytes(json.dumps(prov, indent=1, ensure_ascii=False).encode())
        if json.loads(prov_tmp.read_text())["goldens"][golden_file]["sha256"] != sha256(tmp):
            raise SystemExit(f"{prov_tmp}: re-read provenance is inconsistent")
        if golden.exists():
            os.replace(golden, old)
        try:
            os.replace(tmp, golden)
            os.replace(prov_tmp, prov_path)
        except BaseException:
            if old.exists():
                os.replace(old, golden)
            else:
                golden.unlink(missing_ok=True)
            raise
        old.unlink(missing_ok=True)
    finally:
        prov_tmp.unlink(missing_ok=True)
        tmp.unlink(missing_ok=True)


def selftest():
    """Refuses mixing before writing, publication failure leaves no orphan golden,
    n-gram paths outside `ngram/` are refused."""
    import tempfile
    from unittest import mock

    for bad in ("/external/table.bin", "../table.bin", "a/../../t.bin", ""):
        try:
            C.ngram_table({"file": bad})
        except SystemExit:
            pass
        else:
            raise AssertionError(f"n-gram path {bad!r} accepted")
    assert C.ngram_table({"file": "ngram_e4m3.bin"}) == "ngram/ngram_e4m3.bin"

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        a = {"weights": {"x": "1"}, "config_sha256": "c", **environment()}

        def stage(name, data):
            staged = out / (name + ".new")
            staged.write_bytes(data)
            return staged

        for name, data in (("layers.safetensors", b"A-layers"), ("full.safetensors", b"A-full")):
            publish(out, name, stage(name, data), a, {})
        before = {p.name: p.read_bytes() for p in out.iterdir()}
        for key, value in (("weights", {"x": "2"}), ("config_sha256", "d"), ("torch", "0")):
            b = {**a, key: value}
            try:
                publish(out, "full.safetensors", stage("full.safetensors", b"B-full"), b, {})
            except SystemExit:
                pass
            else:
                raise AssertionError(f"mixing accepted on {key}")
            after = {p.name: p.read_bytes() for p in out.iterdir()}
            assert after == before, f"files modified despite the refusal ({key})"

        # Failure at each write step: the published state stays the old one, with no residue.
        real_replace = os.replace
        for fail_at in range(3):
            calls = []

            def flaky(src, dst, fail_at=fail_at, calls=calls):
                calls.append(dst)
                if len(calls) == fail_at + 1:
                    raise OSError("simulated failure")
                real_replace(src, dst)

            with mock.patch.object(os, "replace", flaky):
                try:
                    publish(out, "full.safetensors", stage("full.safetensors", b"A-full-x"), a, {})
                except OSError:
                    pass
                else:
                    raise AssertionError(f"simulated failure {fail_at} ignored")
            after = {p.name: p.read_bytes() for p in out.iterdir()}
            assert after == before, f"state modified after the failure {fail_at}"
        staged = stage("full.safetensors", b"A-full-y")
        with mock.patch.object(Path, "write_bytes", side_effect=OSError("disque plein")):
            try:
                publish(out, "full.safetensors", staged, a, {})
            except OSError:
                pass
            else:
                raise AssertionError("provenance write failure ignored")
        assert {p.name: p.read_bytes() for p in out.iterdir()} == before

        publish(out, "full.safetensors", stage("full.safetensors", b"A-full-2"), a, {})  # same origin: accepted
        assert (out / "full.safetensors").read_bytes() == b"A-full-2"
        prov = json.loads((out / "provenance.json").read_text())
        assert prov["goldens"]["full.safetensors"]["sha256"] == sha256(out / "full.safetensors")
        assert sorted(p.name for p in out.iterdir()) == ["full.safetensors", "layers.safetensors", "provenance.json"]
    print("selftest provenance: ok")


def run_layers(qdir, tokenizer, text, out):
    source = source_entry(qdir)
    check_compatible(out, "layers.safetensors", source)
    tc = C.text_config(qdir)
    weights = C.QWeights(qdir)
    ids_list = Tokenizer.from_file(tokenizer).encode(Path(text).read_text()).ids[:8000]
    assert len(ids_list) == 8000, len(ids_list)
    ids = torch.tensor([ids_list])
    n = ids.shape[1]
    pos, mask = C.rope(tc, n), C.causal_mask(n)
    h = C.embed(tc, weights, ids)
    tensors = {"input_ids": ("I64", (n,), np.array(ids_list, dtype=np.int64).tobytes())}
    for index in range(4):
        started = time.time()
        layer = C.build_layer(tc, index, weights)
        cap = {}
        layer.mlp.gate.register_forward_hook(
            lambda _m, _i, o: cap.update(logits=o[0].clone(), ids=o[2].clone()))
        if layer.layer_type != "linear_attention":
            layer.self_attn.indexer.register_forward_hook(lambda _m, _i, o: cap.update(mask=o.clone()))
        with C.TopkCapture() as topk:
            h = layer(h, position_embeddings=pos, attention_mask=mask, conv_mask=None,
                      past_key_values=None, ple_input_ids=ids)
        tensors[f"layer.{index}"] = ("F32", tuple(h.shape[1:]), h[0].float().numpy().tobytes())
        r = cap["ids"].to(torch.int64)
        tensors[f"routing.{index}"] = ("I64", tuple(r.shape), r.numpy().tobytes())
        lg = cap["logits"].float()
        tensors[f"router_logits.{index}"] = ("F32", tuple(lg.shape), lg.numpy().tobytes())
        if "mask" in cap:
            m = cap["mask"][0, 0].to(torch.uint8)
            tensors[f"qsa_mask.{index}"] = ("U8", tuple(m.shape), m.numpy().tobytes())
            compress = tc.indexer_compress_ratio
            it = iter(topk.indexer)
            rows = [next(it) if (i + 1) // compress > 0 else torch.zeros(0) for i in range(n)]
            assert next(it, None) is None, "scores d'indexeur en surnombre"
            flat, offsets = C.flatten_scores(rows)
            tensors[f"qsa_scores.{index}"] = ("F32", flat.shape, flat.tobytes())
            tensors[f"qsa_offsets.{index}"] = ("I64", offsets.shape, offsets.tobytes())
        del layer
        print(f"couche {index}: {time.time() - started:.0f} s, pic RSS {C.footprint_gb():.1f} Go", flush=True)
    tmp = out / "layers.safetensors.tmp"
    C.write_safetensors(tmp, tensors, {"tokens": n})
    publish(out, "layers.safetensors", tmp, source, {"tokens": n, "text": str(text), "text_sha256": sha256(text)})


def run_full(qdir, tokenizer, out):
    source = source_entry(qdir)
    check_compatible(out, "full.safetensors", source)
    tc = C.text_config(qdir)
    weights = C.QWeights(qdir)
    tok = Tokenizer.from_file(tokenizer)
    ids = [torch.tensor([tok.encode(p).ids]) for p in PROMPTS]
    pos = [C.rope(tc, t.shape[1]) for t in ids]
    masks = [C.causal_mask(t.shape[1]) for t in ids]
    hs = [C.embed(tc, weights, t) for t in ids]
    started = time.time()
    for index in range(tc.num_hidden_layers):
        layer = C.build_layer(tc, index, weights)
        hs = [layer(h, position_embeddings=p, attention_mask=m, conv_mask=None, past_key_values=None,
                    ple_input_ids=t) for h, p, m, t in zip(hs, pos, masks, ids)]
        del layer
        print(f"couche {index}: {time.time() - started:.0f} s, pic RSS {C.footprint_gb():.1f} Go", flush=True)
    mixer = C.M.Qwen4ExpTextGatedResidual(tc, use_combine=False)
    mixer.load_state_dict({k: weights.dense(f"model.language_model.hyper_connection_mixer.{k}")
                           for k in mixer.state_dict()})
    head = weights.dense("lm_head.weight")
    tensors = {}
    for i, (h, t) in enumerate(zip(hs, ids)):
        logits = mixer(h)[0] @ head.T
        tensors[f"prompt.{i}.ids"] = ("I64", (t.shape[1],), t[0].numpy().astype(np.int64).tobytes())
        tensors[f"prompt.{i}.logits"] = ("F32", tuple(logits.shape), logits.float().numpy().tobytes())
    tmp = out / "full.safetensors.tmp"
    C.write_safetensors(tmp, tensors, {"prompts": json.dumps(PROMPTS)})
    publish(out, "full.safetensors", tmp, source, {"prompts": PROMPTS})


# Positions whose logits `--long` freezes: one in 16, plus the last 64 (full
# logits would weigh 4 GB at 4096 tokens).
LONG_TOKENS = 4096


def long_positions(n):
    return sorted(set(range(0, n, 16)) | set(range(max(0, n - 64), n)))


def run_long(qdir, tokenizer, text, out):
    """Full model on the first 4096 tokens of the text: routing and router logits of
    each layer, indexer mask and scores of the QSA layers
    (sparse selection beyond 2051 tokens), final logits at the
    `long_positions` positions. On QSA layers, the full input residual and the output at the
    `long_positions` positions: the Rust oracle re-anchors each QSA layer on
    the torch input, with no accumulated drift."""
    source = source_entry(qdir)
    check_compatible(out, "long.safetensors", source)
    tc = C.text_config(qdir)
    weights = C.QWeights(qdir)
    ids_list = Tokenizer.from_file(tokenizer).encode(Path(text).read_text()).ids[:LONG_TOKENS]
    assert len(ids_list) == LONG_TOKENS, len(ids_list)
    ids = torch.tensor([ids_list])
    n = ids.shape[1]
    pos, mask = C.rope(tc, n), C.causal_mask(n)
    h = C.embed(tc, weights, ids)
    tensors = {"input_ids": ("I64", (n,), np.array(ids_list, dtype=np.int64).tobytes())}
    keep = torch.tensor(long_positions(n))
    started = time.time()
    for index in range(tc.num_hidden_layers):
        layer = C.build_layer(tc, index, weights)
        cap = {}
        layer.mlp.gate.register_forward_hook(
            lambda _m, _i, o: cap.update(logits=o[0].clone(), ids=o[2].clone()))
        qsa = layer.layer_type != "linear_attention"
        if qsa:
            layer.self_attn.indexer.register_forward_hook(lambda _m, _i, o: cap.update(mask=o.clone()))
            x = h[0].float()
            tensors[f"qsa_input.{index}"] = ("F32", tuple(x.shape), x.numpy().tobytes())
        with C.TopkCapture() as topk:
            h = layer(h, position_embeddings=pos, attention_mask=mask, conv_mask=None,
                      past_key_values=None, ple_input_ids=ids)
        if qsa:
            y = h[0][keep].float()
            tensors[f"qsa_output.{index}"] = ("F32", tuple(y.shape), y.numpy().tobytes())
        r = cap["ids"].to(torch.int64)
        tensors[f"routing.{index}"] = ("I64", tuple(r.shape), r.numpy().tobytes())
        lg = cap["logits"].float()
        tensors[f"router_logits.{index}"] = ("F32", tuple(lg.shape), lg.numpy().tobytes())
        if "mask" in cap:
            m = cap["mask"][0, 0].to(torch.uint8)
            tensors[f"qsa_mask.{index}"] = ("U8", tuple(m.shape), m.numpy().tobytes())
            compress = tc.indexer_compress_ratio
            it = iter(topk.indexer)
            rows = [next(it) if (i + 1) // compress > 0 else torch.zeros(0) for i in range(n)]
            assert next(it, None) is None, "scores d'indexeur en surnombre"
            flat, offsets = C.flatten_scores(rows)
            tensors[f"qsa_scores.{index}"] = ("F32", flat.shape, flat.tobytes())
            tensors[f"qsa_offsets.{index}"] = ("I64", offsets.shape, offsets.tobytes())
        del layer
        print(f"couche {index}: {time.time() - started:.0f} s, pic RSS {C.footprint_gb():.1f} Go", flush=True)
    mixer = C.M.Qwen4ExpTextGatedResidual(tc, use_combine=False)
    mixer.load_state_dict({k: weights.dense(f"model.language_model.hyper_connection_mixer.{k}")
                           for k in mixer.state_dict()})
    head = weights.dense("lm_head.weight")
    logits = mixer(h)[0][keep] @ head.T
    tensors["logit_positions"] = ("I64", tuple(keep.shape), keep.numpy().astype(np.int64).tobytes())
    tensors["logits"] = ("F32", tuple(logits.shape), logits.float().numpy().tobytes())
    tmp = out / "long.safetensors.tmp"
    C.write_safetensors(tmp, tensors, {"tokens": n})
    publish(out, "long.safetensors", tmp, source,
            {"tokens": n, "text": str(text), "text_sha256": sha256(text), "logit_positions": "16k + last 64",
             "qsa_anchors": "qsa_input complet, qsa_output aux logit_positions"})


def run_mtp(qdir, out):
    """MTP layer on the 4095 `(h_t, tok_{t+1})` pairs of the long golden. Row `t`
    of the MTP history at RoPE position `t` (relative RoPE: a constant
    shift changes attention only up to rounding). Frozen: `h` and the input
    tokens, the fc input and the hc output at the positions, routing, indexer mask
    and scores, head logits at the positions."""
    from safetensors import safe_open

    source = source_entry(qdir)
    check_compatible(out, "mtp_golden.safetensors", source)
    tc = C.text_config(qdir)
    weights = C.QWeights(qdir)
    last = tc.num_hidden_layers - 1
    # The MTP layer is built like the `last` layer: QSA, no PLE.
    assert tc.layer_types[last] == "full_attention" and last + 1 not in tc.ple_layer_ids, \
        "the MTP reference layer must be QSA and have no PLE"
    recorded = load_provenance(out / "provenance.json")["goldens"].get("long.safetensors", {})
    long_sha = sha256(out / "long.safetensors")
    if recorded.get("sha256") != long_sha:
        raise SystemExit(f"{out}/long.safetensors: fingerprint {long_sha} ≠ provenance")
    with safe_open(out / "long.safetensors", framework="np") as golden:
        ids_list = golden.get_tensor("input_ids").tolist()
        x = torch.from_numpy(golden.get_tensor(f"qsa_input.{last}")).float()[None]
    n = len(ids_list)
    ids = torch.tensor([ids_list])
    started = time.time()
    layer = C.build_layer(tc, last, weights)
    with C.TopkCapture():
        h = layer(x, position_embeddings=C.rope(tc, n), attention_mask=C.causal_mask(n),
                  conv_mask=None, past_key_values=None, ple_input_ids=ids)[0]
    del layer
    print(f"layer {last} recomputed: {time.time() - started:.0f} s", flush=True)
    m = n - 1
    h_in, next_ids = h[:m], ids[0, 1:]
    hidden, hc = tc.hidden_size, tc.hc_count
    e_norm = C.M.Qwen4ExpTextRMSNorm(hidden, eps=tc.rms_norm_eps)
    e_norm.weight.data = weights.dense("mtp.pre_fc_norm_embedding.weight").float()
    h_norm = C.M.Qwen4ExpTextRMSNorm(hc * hidden, group_size=hidden, eps=tc.rms_norm_eps)
    h_norm.weight.data = weights.dense("mtp.pre_fc_norm_hidden.weight").float()
    fc_e, fc_h = weights.dense("mtp.fc_embedding.weight"), weights.dense("mtp.fc_hidden.weight")
    e = e_norm(weights.rows("model.language_model.embed_tokens.weight", next_ids.numpy())) @ fc_e.T
    hs = h_norm(h_in).reshape(m, hc, hidden) @ fc_h.T
    res = (hs + e[:, None, :]).reshape(1, m, hc * hidden)
    # QSA-type layer without PLE: the `last` index fixes the type, `prefix` the weights.
    layer = C.build_layer(tc, last, weights, prefix="mtp.layers.0.")
    cap = {}
    layer.mlp.gate.register_forward_hook(
        lambda _m, _i, o: cap.update(logits=o[0].clone(), ids=o[2].clone()))
    layer.self_attn.indexer.register_forward_hook(lambda _m, _i, o: cap.update(mask=o.clone()))
    with C.TopkCapture() as topk:
        y = layer(res, position_embeddings=C.rope(tc, m), attention_mask=C.causal_mask(m),
                  conv_mask=None, past_key_values=None, ple_input_ids=None)
    del layer
    print(f"MTP layer: {time.time() - started:.0f} s, peak RSS {C.footprint_gb():.1f} GB", flush=True)
    keep = torch.tensor(long_positions(m))
    tensors = {
        "mtp_h": ("F32", tuple(h_in.shape), h_in.contiguous().numpy().tobytes()),
        "mtp_next_ids": ("I64", (m,), next_ids.numpy().astype(np.int64).tobytes()),
        "mtp_positions": ("I64", tuple(keep.shape), keep.numpy().astype(np.int64).tobytes()),
    }
    xin, yout = res[0][keep], y[0][keep]
    tensors["mtp_input"] = ("F32", tuple(xin.shape), xin.contiguous().numpy().tobytes())
    tensors["mtp_output"] = ("F32", tuple(yout.shape), yout.contiguous().numpy().tobytes())
    r = cap["ids"].to(torch.int64)
    tensors["routing.0"] = ("I64", tuple(r.shape), r.numpy().tobytes())
    lg = cap["logits"].float()
    tensors["router_logits.0"] = ("F32", tuple(lg.shape), lg.numpy().tobytes())
    mask = cap["mask"][0, 0].to(torch.uint8)
    tensors["qsa_mask.0"] = ("U8", tuple(mask.shape), mask.numpy().tobytes())
    it = iter(topk.indexer)
    rows = [next(it) if (i + 1) // tc.indexer_compress_ratio > 0 else torch.zeros(0) for i in range(m)]
    assert next(it, None) is None, "scores d'indexeur en surnombre"
    flat, offsets = C.flatten_scores(rows)
    tensors["qsa_scores.0"] = ("F32", flat.shape, flat.tobytes())
    tensors["qsa_offsets.0"] = ("I64", offsets.shape, offsets.tobytes())
    mixer = C.M.Qwen4ExpTextGatedResidual(tc, use_combine=False)
    mixer.load_state_dict({k: weights.dense(f"mtp.hyper_connection_mixer.{k}") for k in mixer.state_dict()})
    logits = mixer(y)[0][keep] @ weights.dense("lm_head.weight").T
    tensors["logits"] = ("F32", tuple(logits.shape), logits.float().numpy().tobytes())
    tmp = out / "mtp_golden.safetensors.tmp"
    C.write_safetensors(tmp, tensors, {"pairs": m})
    publish(out, "mtp_golden.safetensors", tmp, source,
            {"pairs": m, "long_sha256": long_sha,
             "positions": "row t at RoPE position t; logits 16k + last 64"})


def main():
    torch.set_num_threads(os.cpu_count() or 8)
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "--selftest":
        selftest()
        return
    if mode == "--layers":
        _, _, qdir, tokenizer, text, out = sys.argv
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        run_layers(qdir, tokenizer, text, out)
    elif mode == "--long":
        _, _, qdir, tokenizer, text, out = sys.argv
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        run_long(qdir, tokenizer, text, out)
    elif mode == "--mtp":
        _, _, qdir, out = sys.argv
        run_mtp(qdir, Path(out))
    elif mode == "--full":
        _, _, qdir, tokenizer, out = sys.argv
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        run_full(qdir, tokenizer, out)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
