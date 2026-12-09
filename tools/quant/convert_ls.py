"""Affine gs64 re-quantization by least squares from the BF16 weights.

  VENV_PY -I -B convert_ls.py --src BF16 --template U4 --dst NEW_DIRECTORY

Recomputes the quantized language_model tensors of the base model; copies
the other tensors and files of the u4 MLX checkpoint given as template, except
tokenizer.json, which is copied verbatim from BF16.
The width (3, 4, 5, 6 or 8 bits) of each tensor follows the template; the fused
gate_up_proj experts (Gemma 4) are split like mlx-lm.
The scale can be negative. The better group between min-max and the fit
is kept after BF16 rounding, without changing the kernels or the format.
Measured result: perplexity +1.7 % versus +2.9 % relative to BF16,
mlx-lm forward, 8160 tokens. This measurement only holds for the tested checkpoint.
With no argument: stdlib self-test of the paths and mapping, without MLX.
"""

import argparse
import gc
import json
import math
import pathlib
import shutil
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import opt_quant  # noqa: E402
import tensor_stream  # noqa: E402
from imatrix import importance_for  # noqa: E402
from tokenizer_sidecar import copy_tokenizer  # noqa: E402


def bf16_key(base):
    if base == "language_model.lm_head":
        return "lm_head.weight"
    if not base.startswith("language_model.model."):
        raise ValueError(f"unrecognized BF16 tensor : {base}")
    return "model.language_model." + base[len("language_model.model."):] + ".weight"


def bf16_tensor(mx, weights, base):
    """BF16 tensor of the quantized module base; fused experts split like mlx-lm."""
    key = bf16_key(base)
    if base + ".weight" in weights:
        return weights[base + ".weight"]
    if key in weights:
        return weights[key]
    marker = ".switch_mlp." if ".switch_mlp." in base else ".switch_glu."
    stem, _, proj = base.rpartition(marker)
    fused = "model.language_model." + stem[len("language_model.model."):]
    fused += ".experts." if marker == ".switch_mlp." else "."
    if proj == "down_proj" and fused + "down_proj" in weights:
        return weights[fused + "down_proj"]
    if proj in ("gate_proj", "up_proj") and fused + "gate_up_proj" in weights:
        gate, up = mx.split(weights[fused + "gate_up_proj"], 2, axis=-2)
        return gate if proj == "gate_proj" else up
    raise ValueError(f"BF16 key missing: {key}")


def validate(src, template, dst):
    if dst.exists() or dst.is_symlink():
        raise FileExistsError(f"existing destination refused : {dst}")
    sources = sorted(src.glob("model*.safetensors"))
    shards = sorted(template.glob("model*.safetensors"))
    if not sources or not shards:
        raise ValueError("src and template must contain model*.safetensors shards")
    if not (template / "config.json").is_file():
        raise ValueError("template: config.json missing")
    if not (src / "tokenizer.json").is_file():
        raise ValueError("src: tokenizer.json missing")
    return sources, shards


def quantized_names(shard):
    return sorted(k.removesuffix(".scales") for k in shard
                  if k.endswith(".scales") and k.startswith("language_model."))


def quantization_spec(config, base):
    spec = dict(config.get("quantization", {}))
    override = spec.get(base, {})
    if not isinstance(override, dict):
        raise ValueError(f"invalid quantized configuration : {base}")
    spec.update(override)
    if (spec.get("bits") not in (3, 4, 5, 6, 8) or spec.get("group_size") != 64
            or spec.get("mode", "affine") != "affine"):
        raise ValueError(f"unsupported format: {base} (affine gs64 3/4/5/6/8 required)")
    return spec["bits"]


def validate_shapes(shard, base, shape, bits):
    if not shape or shape[-1] % 64:
        raise ValueError(f"incompatible BF16 shape : {base}")
    for suffix, columns in ((".weight", shape[-1] * bits // 32),
                            (".scales", shape[-1] // 64), (".biases", shape[-1] // 64)):
        tensor = shard.get(base + suffix)
        if tensor is None or tuple(tensor.shape) != (*shape[:-1], columns):
            raise ValueError(f"incompatible template shape : {base}{suffix}")


def convert(src, template, dst, imatrix=None, imatrix_blend=False,
            block_rows=256, min_free_gib=30, workers=1, uniform_fit=False):
    sources, shards = validate(src, template, dst)
    if imatrix_blend and imatrix is None:
        raise ValueError("--imatrix-blend exige --imatrix")
    if uniform_fit and imatrix is not None:
        raise ValueError("--uniform-fit excludes --imatrix")
    if workers <= 0:
        raise ValueError("positive number of processes required")
    if block_rows <= 0 or not math.isfinite(min_free_gib) or min_free_gib < 0:
        raise ValueError("positive block size and finite non-negative disk reserve required")
    config = json.loads((template / "config.json").read_text())
    allocation = template / "allocation.json"
    if allocation.is_file():
        report = json.loads(allocation.read_text())
        # Templates predating the weight score have no "allocation" field: imatrix.
        if imatrix is None and report.get("allocation", "imatrix") == "imatrix" and not uniform_fit:
            raise ValueError("an imatrix allocation.json template requires --imatrix or --uniform-fit")
        if imatrix is not None and report.get("imatrix_blend", False) != imatrix_blend:
            raise ValueError("--imatrix-blend doit correspondre au mode du template allocation.json")
    # Refusing an existing destination happens even before MLX is imported.
    import mlx.core as mx

    mx.set_default_device(mx.cpu)
    matrix = mx.load(str(imatrix)) if imatrix is not None else None
    weights = tensor_stream.catalog(sources)
    merged = tensor_stream.catalog(shards)
    owner = {key: tensor.path for key, tensor in merged.items()}
    # Validate all modules from the headers, before creating the output.
    bases = sorted(quantized_names(merged),
                   key=lambda base: (shards.index(owner[base + ".scales"]), base))
    for base in bases:
        try:
            x = bf16_tensor(tensor_stream, weights, base)
            bits = quantization_spec(config, base)
            validate_shapes(merged, base, x.shape, bits)
            if x.dtype not in ("BF16", "F16", "F32"):
                raise ValueError(f"incompatible source type : {base}")
            for suffix, dtype in ((".weight", "U32"), (".scales", "BF16"), (".biases", "BF16")):
                if merged[base + suffix].dtype != dtype:
                    raise ValueError(f"incompatible template type : {base}{suffix}")
            importance_for(matrix, base, x.shape[-1])
        except ValueError as error:
            raise ValueError(f"{error} ({owner[base + '.scales'].name})") from None
    tensor_stream.check_space(dst.parent, min_free_gib)
    dst.mkdir(parents=True, exist_ok=False)
    # Unquantized payloads are copied as is. The outputs stay
    # incomplete (.partial) until all fits have succeeded.
    outputs = {path: dst / (path.name + ".partial") for path in shards}
    for path in shards:
        tensor_stream.copy_shard(path, outputs[path], min_free_gib)
    count, err0, err1 = 0, 0.0, 0.0
    total = sum(tensor.nbytes for tensor in merged.values())
    with tensor_stream.cpu_pool(workers) as pool:
        for base in bases:
            source = bf16_tensor(tensor_stream, weights, base)
            bits = quantization_spec(config, base)
            weight = importance_for(matrix, base, source.shape[-1])
            blend = imatrix_blend and weight is not None
            if weight is not None:
                weight = weight.tolist()
            rows = math.prod(source.shape[:-1])
            targets = [(merged[base + suffix], outputs[owner[base + suffix]])
                       for suffix in (".weight", ".scales", ".biases")]
            # No group or blend row is split. The queue holds
            # only `workers` blocks of the current tensor, never the model.
            jobs = ((source, start, min(start + block_rows, rows), bits,
                     weight, blend, targets, min_free_gib)
                    for start in range(0, rows, block_rows))
            print("fitting", count + 1, "/", len(bases), base, bits, "bits", flush=True)
            for block, (error0, error1) in enumerate(
                    tensor_stream.fit_blocks(pool, jobs, workers), 1):
                if matrix is not None and weight is None and base.endswith(".embed_tokens"):
                    error0 /= rows
                    error1 /= rows
                err0 += error0
                err1 += error1
                if block % 128 == 0:
                    print("  rows", min(block * block_rows, rows), "/", rows, flush=True)
            gc.collect()
            count += 1
            print("fitted", count, "/", len(bases), base, bits, "bits",
                  f"MSE ls/minmax {err1 / err0 if err0 else 0:.4f}", flush=True)
    for path in shards:
        tensor_stream.check_space(dst, min_free_gib)
        outputs[path].rename(dst / path.name)
        print("written", path.name, flush=True)
    for path in template.iterdir():
        if path.is_file() and path not in shards and path.name not in ("README.md", "tokenizer.json"):
            tensor_stream.check_space(dst, min_free_gib + path.stat().st_size / 2**30)
            shutil.copy2(path, dst / path.name)
    # The tokenizer comes from the BF16 source: the one in an mlx-lm template may
    # have been rewritten by transformers with the Qwen2 regex.
    copy_tokenizer(src, dst)
    tensor_stream.check_space(dst, min_free_gib + 4096 / 2**30)
    (dst / "README.md").write_text(
        "MLX affine gs64 checkpoint: scales and biases fitted by least squares "
        "from the BF16 tensors, template format kept. "
        + ("Norm weighted by E[x²] * sqrt(row_mean(W²) + W_ij²).\n" if imatrix_blend
           else "Norm weighted by E[x²].\n" if matrix is not None else "Uniform norm.\n"))
    print("done", count, total / 2**30, "GiB", flush=True)


def _self_check():
    import tempfile
    from types import ModuleType
    from unittest.mock import Mock, patch

    assert bf16_key("language_model.lm_head") == "lm_head.weight"
    assert bf16_key("language_model.model.layers.3.mlp.up_proj") == (
        "model.language_model.layers.3.mlp.up_proj.weight")
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        for name in ("src", "template", "existing"):
            (root / name).mkdir()
        src, template, dst = (root / name for name in ("src", "template", "new"))
        for path in (src / "model-1.safetensors", src / "tokenizer.json",
                     template / "model-1.safetensors", template / "config.json"):
            path.write_bytes(b"")
        (template / "config.json").write_text(json.dumps({"quantization": {"bits": 4, "group_size": 64}}))
        assert validate(src, template, dst) == ([src / "model-1.safetensors"],
                                               [template / "model-1.safetensors"])
        for name in ("existing", "template", "src"):
            try:
                convert(src, template, root / name)
                raise AssertionError("existing destination accepted")
            except FileExistsError:
                pass
        assert not dst.exists() and "mlx.core" not in sys.modules
        try:
            convert(src, template, dst, imatrix_blend=True)
            raise AssertionError("blend without imatrix accepted")
        except ValueError as error:
            assert "exige --imatrix" in str(error)
        assert not dst.exists() and "mlx.core" not in sys.modules
        # The missing key is in the last shard: no output is started,
        # even if the first shard and its BF16 key are valid.
        second = template / "model-2.safetensors"
        second.write_bytes(b"")
        base = "language_model.model.layers.0.mlp.up_proj"
        mx = ModuleType("mlx.core")
        mx.cpu = "cpu"
        mx.set_default_device = Mock()
        headers = {
            str(src / "model-1.safetensors"): {bf16_key(base): Mock(shape=(64, 64), dtype="BF16")},
            str(template / "model-1.safetensors"): {
                base + ".weight": Mock(shape=(64, 8), dtype="U32"),
                base + ".scales": Mock(shape=(64, 1), dtype="BF16"),
                base + ".biases": Mock(shape=(64, 1), dtype="BF16")},
            str(second): {"language_model.lm_head.scales": Mock()},
            str(root / "imatrix.safetensors"): {},
        }
        for path, entries in headers.items():
            for tensor in entries.values():
                tensor.path = pathlib.Path(path)
        mx.load = Mock(return_value={})
        mlx = ModuleType("mlx")
        mlx.core = mx
        with (patch.dict(sys.modules, {"mlx": mlx, "mlx.core": mx}),
              patch.object(tensor_stream, "catalog",
                           side_effect=lambda paths: {key: value for path in paths
                                                      for key, value in headers[str(path)].items()}),
              patch.object(opt_quant, "fit") as fit):
            try:
                convert(src, template, dst)
                raise AssertionError("missing BF16 key accepted")
            except ValueError as error:
                assert "lm_head.weight" in str(error)
            assert not dst.exists()
            fit.assert_not_called()
            try:
                convert(src, template, dst, root / "imatrix.safetensors")
                raise AssertionError("incomplete imatrix accepted")
            except ValueError as error:
                assert "imatrix absente" in str(error)
            assert not dst.exists()
            fit.assert_not_called()
    # Gemma 4 fused experts: upper half of gate_up_proj = gate, lower half = up.
    mx = ModuleType("mlx.core")
    mx.split = Mock(return_value=("G", "U"))
    stem = "language_model.model.layers.2.experts.switch_glu."
    fused = {"model.language_model.layers.2.experts.gate_up_proj": "GU",
             "model.language_model.layers.2.experts.down_proj": "D"}
    assert [bf16_tensor(mx, fused, stem + p) for p in ("gate_proj", "up_proj", "down_proj")] == [
        "G", "U", "D"]
    mx.split.assert_called_with("GU", 2, axis=-2)
    # Qwen MoE places the fused tensors under mlp.experts, then creates switch_mlp.
    stem = "language_model.model.layers.2.mlp.switch_mlp."
    fused_qwen = {"model.language_model.layers.2.mlp.experts.gate_up_proj": "GU",
                  "model.language_model.layers.2.mlp.experts.down_proj": "D"}
    assert [bf16_tensor(mx, fused_qwen, stem + p) for p in ("gate_proj", "up_proj", "down_proj")] == [
        "G", "U", "D"]
    try:
        bf16_tensor(mx, fused, "language_model.model.layers.2.mlp.up_proj")
        raise AssertionError("missing key accepted")
    except ValueError:
        pass
    opt_quant._self_check()
    config = {"quantization": {"bits": 4, "group_size": 64, base: {"bits": 6}}}
    assert quantization_spec(config, base) == 6
    for bits in (3, 4, 5, 6, 8):
        assert quantization_spec({"quantization": {"bits": bits, "group_size": 64}}, base) == bits
        shard = {base + suffix: Mock(shape=(2, columns)) for suffix, columns in (
            (".weight", 128 * bits // 32), (".scales", 2), (".biases", 2))}
        validate_shapes(shard, base, (2, 128), bits)
        try:
            validate_shapes(shard, base, (2, 128), 8 if bits != 8 else 4)
            raise AssertionError("inconsistent template width accepted")
        except ValueError:
            pass
    for field, value in (("bits", 7), ("group_size", 32), ("mode", "mxfp4")):
        bad = {"quantization": {"bits": 4, "group_size": 64, field: value}}
        try:
            quantization_spec(bad, base)
            raise AssertionError("invalid format accepted")
        except ValueError:
            pass


def main():
    if len(sys.argv) == 1:
        _self_check()
        print("convert_ls: self-test ok (no conversion)")
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=pathlib.Path, required=True, help="BF16 checkpoint")
    parser.add_argument("--template", type=pathlib.Path, required=True, help="affine gs64 MLX checkpoint (3/4/5/6/8 bits)")
    parser.add_argument("--dst", type=pathlib.Path, required=True, help="destination that must not exist")
    parser.add_argument("--imatrix", type=pathlib.Path, help="E[x²] importance per column; missing linear layers rejected")
    parser.add_argument("--workers", type=int, default=1, help="CPU processes; memory scales with the count (default: 1)")
    parser.add_argument("--block-rows", type=int, default=256, help="rows per CPU block (default: 256)")
    parser.add_argument("--min-free-gib", type=float, default=30, help="minimum disk reserve in GiB")
    parser.add_argument("--imatrix-blend", action="store_true",
                        help="weight E[x²] by sqrt(row_mean(W²) + W_ij²)")
    parser.add_argument("--uniform-fit", action="store_true",
                        help="explicit uniform fit on an imatrix allocation template (ablation E1)")
    args = parser.parse_args()
    if args.imatrix_blend and args.imatrix is None:
        parser.error("--imatrix-blend exige --imatrix")
    convert(args.src, args.template, args.dst, args.imatrix, args.imatrix_blend,
            args.block_rows, args.min_free_gib, args.workers, args.uniform_fit)


if __name__ == "__main__":
    main()
