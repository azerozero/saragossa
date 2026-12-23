"""Standalone bench campaign: one command, one night, raw data.

  python3 -I -B bench/competitors/campaign.py run RUN_DIR [options]   # campaign (resumable)
  python3 -I -B bench/competitors/campaign.py run RUN_DIR --dry-run   # check everything without measuring
  python3 -I -B campaign.py                                            # stdlib self-test

`run` first freezes the plan in RUN_DIR/freeze.json (engine commits, versions
and sources, binaries, weight SHA-256, hardware, macOS, prompts), then runs
the queue of entries in an interleaved order: per model, the configurations
go round-robin, with the order reversed at each repetition (ABBA). One entry
= one server load, one uncounted warm-up, then one measured request per
prompt length, in an order balanced across repetitions. By default each pair
determines whether its configuration needs a third. --reps N fixes the count.

Each entry runs under `tools/gpulock.py` (GPU lock), in a subprocess of this
script. Before each measured request: loadavg < 2 and no other process above
50 % CPU, otherwise wait without limit; thermal state and memory pressure
are recorded. Watchdog: load timeout, absolute per-request timeout, fallback
SIGALRM; only processes launched here are stopped.

Resume skips entries with `entry_done` and replays interrupted entries with
a new `attempt`. An unfinished tail is saved as `journal.jsonl.partial-*`
before appending. Review any broken internal line before resuming or reusing
an older journal, even if a later attempt succeeded. At the end:
`summary.json` (OK/failure counts, no conclusion) and the `DONE` file.
"""

import argparse
from collections import Counter
import hashlib
import json
import math
import os
import pathlib
import platform
import re
import signal
import struct
import subprocess
import sys
import threading
import time

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

import client  # noqa: E402
import sensors  # noqa: E402
from client import port_free, wait_port_free  # noqa: E402
from config import map_strings, sanitize  # noqa: E402
from results import read_results  # noqa: E402

PORT = 18090
CTX = 36864                      # 32768 + output + margin
MAX_TOKENS = 256
WARMUP_TOKENS = 32
LENGTHS = (512, 4096, 16384, 32768)
EXTENDED_LENGTHS = tuple(sorted((*LENGTHS, 1024, 8192)))
REPEAT_THRESHOLD_PCT = 3
QWEN4 = "qwen4-35b-a3b"
LOAD_TIMEOUT_S = 2400            # includes mistral.rs ISQ and BF16
REQUEST_DEADLINE_S = 1800
LOAD_MAX, CPU_MAX = 2.0, 50.0
# Entry statuses replayed on resume: interruption, port still held.
RETRY = {"interrupted", "port_busy"}
COOLDOWN_MISSING_S, COOLDOWN_MAX_S, COOLDOWN_C = 45, 300, 50
COOLDOWN_FLAGS = ("thermal_timeout", "missing_sensor")
NONCE_LINE = "Request id: {nonce}\n\n"   # 16 digits = 16 tokens (prompts.py)
INSTRUCTION = ("\n\nAbove is Rust source code. Write a detailed technical review of it: "
               "explain the purpose of each main type and function, how they interact, and "
               "the invariants they rely on. Write at least 600 words.")


# --- Inventory: models, engines, configurations ------------------------------

def model_roots():
    """Keep local.env overrides. A standalone campaign needs no wiki or Rust corpus."""
    if pathlib.Path(os.environ.get("BENCH_ENV", HERE / "local.env")).is_file():
        from config import path  # noqa: PLC0415
        return path("MODELS"), path("AI_MODEL")
    return (pathlib.Path(os.environ.get("MODELS", REPO / "models")).resolve(),
            pathlib.Path(os.environ.get("AI_MODEL", REPO / "ai_model")).resolve())


def inventory(ext, models, ai):
    """Weights per model and per engine; None = format not available locally."""
    gguf = ai / "Qwen3.8-27B-GGUF-bench"
    ggml = ai / "Qwen3.8-27B-GGUF-ggml"
    vlm = ext / "mlx-vlm/drafters"        # previously converted Qwen3 drafters
    q4 = ai / "Qwen4-35B-A3B-GGUF"

    return {
        "27b-4bit": {
            "mlx": models / "Qwen3.8-27B-4bit", "bf16": ai / "Qwen3.8-27B-BF16",
            "dflash": models / "Qwen3.8-27B-DFlash2", "mtp_sidecar": None,
            "gguf": gguf / "Qwen3.8-27B-Q4_K_M.gguf", "gguf_mtp": gguf / "mtp-Qwen3.8-27B-Q4_0-pure.gguf",
            "gguf_dflash": ai / "Qwen3.8-27B-DFlash2-GGUF/Qwen3.8-27B-DFlash2-BF16.gguf",
            "nvfp4": models / "nvfp4/Qwen3.8-27B-NVFP4",
            "vlm_mtp": vlm / "Qwen3.8-27B-MTP-4bit", "vlm_dflash": vlm / "Qwen3.8-27B-DFlash2-4bit",
        },
        QWEN4: {
            # The 35B uses qwen4_moe. Flash-Next (qwen4_exp) has a different trunk and head.
            "mlx": models / "Qwen4-35B-A3B-oQ4e-mtp",
            "u4": ai / "Qwen4-35B-A3B-u4",
            "dflash": models / "Qwen4-35B-A3B-DFlash2",
            "vlm_dflash": vlm / "Qwen4-35B-A3B-DFlash2-4bit",
            "gguf": q4 / "Qwen4-35B-A3B-Q4_0.gguf",
            "gguf_mtp": q4 / "mtp-Qwen4-35B-A3B-Q4_0.gguf",
            "gguf_dflash": ai / "Qwen4-35B-A3B-DFlash2-GGUF/Qwen4-35B-A3B-DFlash2-BF16.gguf",
        },
        "35b-a3b-4bit": {
            "mlx": ai / "Qwen3.6-35B-A3B-4bit", "bf16": None,
            "dflash": ai / "Qwen3.6-35B-A3B-DFlash2",
            "mtp_sidecar": ai / "Qwen3.6-35B-A3B-4bit/mtp-official/mtp.safetensors",
            "gguf": None, "gguf_mtp": None, "gguf_dflash": None, "nvfp4": None,
            "vlm_mtp": vlm / "Qwen3.6-35B-A3B-MTP-4bit",
            "vlm_dflash": vlm / "Qwen3.6-35B-A3B-DFlash2-4bit",
        },
        "27b-bf16": {
            "mlx": ai / "Qwen3.8-27B-BF16", "bf16": ai / "Qwen3.8-27B-BF16",
            "dflash": models / "Qwen3.8-27B-DFlash2", "mtp_sidecar": None,
            "gguf": ggml / "Qwen3.8-27B-BF16.gguf", "gguf_mtp": ggml / "mtp-Qwen3.8-27B-BF16.gguf",
            "gguf_dflash": ai / "Qwen3.8-27B-DFlash2-GGUF/Qwen3.8-27B-DFlash2-BF16.gguf",
            "nvfp4": None,
            "vlm_mtp": ai / "Qwen3.8-27B-BF16", "vlm_dflash": models / "Qwen3.8-27B-DFlash2",
        },
    }


def engines(ext, sar_bin):
    """Binaries and sources; versions are recorded at freeze time."""
    return {
        "saragossa": {"bin": sar_bin, "source": "origin/main, cargo build --release"},
        "llama": {"bin": ext / "llama.cpp/b13590/llama-b13590/llama-server",
                  "source": "github.com/ggml-org/llama.cpp b13590 (a803b44ea), "
                            "llama-b13590-bin-macos-arm64.tar.gz, sha256 "
                            "9810bfdd8289ab0c82d3f80668d4752e41359c024182748bc872c064f3e7688c"},
        "mlx": {"bin": ext / "mlx-lm/venv/bin/python",
                "source": "PyPI mlx-lm 0.32.2 (mlx 0.33.0), dedicated venv"},
        "mlx-vlm": {"bin": ext / "mlx-vlm/venv/bin/python",
                    "source": "PyPI mlx-vlm 0.8.5 (mlx 0.33.0, transformers 5.27.1), dedicated venv"},
        "llmd": {"bin": ext / "llmd/llmd",
                 "source": "zml/homebrew-zml llmd 20261114.0, mirror.zml.ai tar.zst, sha256 9fd6d1c6…"},
        "ollama": {"bin": ext / "ollama/v0.40.16/ollama",
                   "source": "github.com/ollama/ollama release v0.40.16, ollama-darwin.tgz, sha256 a7437174…"},
        "mistralrs": {"bin": ext / "mistralrs/v0.9.5/mistralrs",
                      "source": "github.com/EricLBuehler/mistral.rs release v0.9.5, "
                                "mistralrs-metal-aarch64-apple-darwin.tar.gz, sha256 dcfb2e6c…"},
    }


# Settings and their source (each engine's "best documented config").
SOURCES = {
    "saragossa": "serve defaults; prefix caches off; MTP depth 2 frozen in night1 "
                 "(matrix.frozen.json); DFlash tree by default (PR #97-#104); 35B MTP head "
                 "via SARAGOSSA_RUST_MTP_SIDECAR for Qwen3.6 (docs/perf/mtp-pairwise.md). "
                 "Qwen4: serve --speculation off|mtp|dflash, DEFAULT_MTP_DEPTH 1 (qwen4_generation.rs)",
    "llama": "27B night1 matrix.frozen.json: -fa on, -ngl all, KV f16, -b 2048 -ub 512, "
             "prompt cache off, DFlash --spec-draft-n-max 3, MTP --spec-draft-n-max 1 "
             "(Qwen4 opt-in llama-mtp-n1 only). Qwen4 llama-mtp follows the model card "
             "#mtp: --spec-type draft-mtp at default depth.",
    # Qwen/Qwen4-35B-A3B. convert-hf hashes the original file bytes.
    "qwen4_u4_conversion": {
        "format": "saragossa-convert-hf/1", "bits": 4, "fit": "LeastSquares",
        "recipe": "qwen4-moe-bf16-routing-v1", "ls_revision": 1,
        "keep_8bit": [], "keep_bf16": [],
        "tokenizer": {
            "file": "tiktoken.model",
            "sha256": "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315",
            "config_sha256": "905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15",
        },
        "source_config_sha256": "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba",
    },
    "qwen4_gguf": {
        "repo": "bartowski/Qwen4-35B-A3B-GGUF",
        "revision": "beca70cfdea28322e3ed11e224848936fb0ccfc6",
        "lfs_sha256": "5e11353aa0d491b399c67f6a27faec40574f33d85c8c6359a3fe1951c541f196",
        "quantizer": "llama.cpp b12969", "imatrix": True, "bpw": 4.57,
        "template_override": "--chat-template-file replaces the embedded GGUF chat template",
    },
    "qwen4_dflash_conversion": {
        "revision": "6d44fea7edb4770532ca2e11ddb2b9cc37841959",
        "command": (
            "python3 -I -B $SARAGOSSA_ROOT/tools/gpulock.py run --owner bench --prio 25 -- "
            "nice -n 10 env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2 "
            "$LLAMA_CPP/.venv/bin/python -B $LLAMA_CPP/convert_hf_to_gguf.py "
            "$MODELS/Qwen4-35B-A3B-DFlash2 "
            "--target-model-dir $DFLASH_TARGET "
            "--model-name Qwen4-35B-A3B-DFlash2 --outtype bf16 "
            "--outfile $AI_MODEL/Qwen4-35B-A3B-DFlash2-GGUF/Qwen4-35B-A3B-DFlash2-BF16.gguf"),
        "target_model_dir": "$DFLASH_TARGET holds the Qwen4-35B-A3B config.json of the "
                            "target snapshot c93e56b plus tokenizer-compat/, "
                            "because the oQ4e MLX export ships no Hugging Face tokenizer",
        "output_sha256": "cc808009bca1e6f0c66f9c797261bbda6606f78a4d128355faa452259f9296ad",
        "history": "7b923e60a failed in conversion/qwen4exp.py:64 (fixed upstream in "
                   "e24105d) and its runtime lacked target_feature_tap (fixed in 6d44fea)",
    },
    "mlx": "night1 matrix.frozen.json : --prefill-step-size 2048, prompt cache 0, one stream",
    "mlx-vlm": "mlx-vlm 0.8.5: Qwen4 AR or bundled qwen4_moe MTP (mtp_split.py). "
               "Qwen3: DFlash2 drafter converted to "
               "4 bits (`mlx_vlm.convert --quantize --q-bits 4 --q-group-size 64`) for the "
               "4-bit targets, original BF16 for the BF16 target, adaptive verification 3 to 5 rows; "
               "MTP: native head extracted with `mlx_vlm.split_mtp --q-bits 4 --q-group-size 64` "
               "(27B from the local BF16, 35B from Qwen/Qwen3.6-35B-A3B@345d467b, shards "
               "25-26, LFS sha verified), grouped BF16 head for the BF16 target; MTP block 3 "
               "(depth 1 + 2, splitter default); --prefill-step-size 2048, "
               "--max-num-seqs 1, APC off; greedy",
    "llmd": "night1 matrix.frozen.json : --token-batch-size=2048 --prefill-chunk-size=2048 "
            "--top-k=1 (--topk removed in 20261114), fractions 0.5/0.5 (4 bits); BF16: 0.85/0.3 to fit 54 GB; "
            "native drafter retried (failed with 20261029)",
    "ollama": "envconfig v0.40.16 : OLLAMA_FLASH_ATTENTION=1, KV f16, NUM_PARALLEL=1, "
              "KEEP_ALIVE=-1, num_gpu 999 ; local GGUFs via Modelfile (no GGUF speculative decoding)",
    "mistralrs": "docs v0.9.5 guides/perf/speculative-decoding: `--quant 4` from the BF16 "
                 "(ISQ), `--mtp` (built-in head), `--mtp-model` DFlash 2, paged attention auto "
                 "on Metal; --max-seqs 1, --prefix-cache-n 0",
}

SAR_ENV = {"SARAGOSSA_SERVE_PREFIX_CACHE": "0", "SARAGOSSA_RUST_PREFIX_CACHE": "0",
           "SARAGOSSA_API_KEY": "bench"}


# Non-default depths are available only via --configs.
OPT_IN_CONFIGS = {"sar-mtp3", "sar-mtp4", "llama-mtp-n1"}


def invalid(reason):
    """An expected input is missing or invalid. Design exclusions have only a reason."""
    return {"unsupported": str(reason), "preflight_error": True}


def llama_config(w, eng, port, mode, *, ctx=CTX, bundled=False, alias="qwen38", draft_max=None):
    template = w.get("vlm", w["mlx"]) / "chat_template.jinja"
    argv = [str(eng["llama"]["bin"]), "-m", str(w["gguf"]), "--host", "127.0.0.1",
            "--port", port, "--alias", alias, "-np", "1", "-ngl", "all", "-fa", "on", "-c", str(ctx),
            "-ctk", "f16", "-ctv", "f16", "--no-cache-prompt", "-cram", "0",
            "--no-context-shift", "--jinja", "--chat-template-file", str(template),
            "--reasoning", "off", "--reasoning-format", "none", "-b", "2048", "-ub", "512"]
    files = [w["gguf"], template]
    if mode != "ar":
        argv += ["--spec-type", f"draft-{mode}"]
        if draft_max is not None:
            argv += ["--spec-draft-n-max", str(draft_max)]
        if not bundled:
            draft = w[f"gguf_{mode}"]
            argv += ["--spec-draft-model", str(draft), "-ngld", "all", "-ctkd", "f16", "-ctvd", "f16"]
            files.append(draft)
    return {"engine": "llama", "env": {}, "model_name": alias, "argv": argv, "files": files}


def vlm_config(eng, port, target, mode, draft=None):
    argv = [str(eng["mlx-vlm"]["bin"]), "-I", "-m", "mlx_vlm", "server", "--model",
            str(target), "--host", "127.0.0.1", "--port", port, "--prefill-step-size", "2048",
            "--max-num-seqs", "1"]
    files = [target]
    if mode != "ar":
        argv += ["--draft-model", str(draft), "--draft-kind", mode]
        if draft != target:
            files.append(draft)
    return {"engine": "mlx-vlm", "model_name": str(target), "files": files, "argv": argv,
            "env": {"APC_ENABLED": "0", "APC_DISK_ENABLED": "0", "MLX_VLM_MAX_NUM_SEQS": "1"}}


def converted_draft(weights_sha256, draft):
    """True when the hashed draft is the file the recorded conversion produced."""
    entry = weights_sha256.get(str(draft))
    return bool(entry) and entry["sha256"] == SOURCES["qwen4_dflash_conversion"]["output_sha256"]


def qwen4_llama_dflash(w, eng, port, ctx):
    from weights_report import gguf_tensors

    draft = w["gguf_dflash"]
    if not draft.is_file():
        return invalid(
            "llama.cpp b13590 common/speculative.cpp requires a DFlash GGUF for "
            "--spec-type draft-dflash --spec-draft-model. No Qwen4-35B-A3B draft at "
            f"{draft}. See engines.llama.qwen4_dflash_conversion for the BF16 conversion command.")
    try:
        header, _ = gguf_tensors(draft)
        meta = header["metadata"]
        if meta.get("general.architecture") != "dflash" or not re.search(
                r"qwen4[ -]35b[ -]a3b", meta.get("general.name", ""), re.I):
            raise ValueError(f"{draft}: expected a Qwen4-35B-A3B DFlash GGUF")
    except (OSError, ValueError, struct.error) as error:
        return invalid(error)
    return llama_config(w, eng, port, "dflash", alias="qwen4", ctx=ctx)


def qwen4_llama(w, eng, port, ctx):
    """Inspect only the GGUF header and tensor directory. b13590 supports bundled MTP."""
    from qwen4_tokenizer import TEMPLATE
    from weights_report import gguf_tensors

    dflash = qwen4_llama_dflash(w, eng, port, ctx)
    try:
        header, tensors = gguf_tensors(w["gguf"])
        metadata = header["metadata"]
        if metadata.get("qwen4exp.block_count") not in (40, 41):
            raise ValueError("expected Qwen4-35B-A3B (40 layers plus optional MTP)")
    except (OSError, ValueError, struct.error) as error:
        rows = {key: invalid(error) for key in ("llama-ar", "llama-mtp", "llama-mtp-n1")}
        rows["llama-dflash"] = dflash if "unsupported" in dflash else invalid(error)
        return rows
    bundled = any(".nextn." in name for name, *_ in tensors)
    provenance = {**SOURCES["qwen4_gguf"], "bundled_nextn": bundled,
                  "tensor_types": dict(Counter(dtype for _, dtype, *_ in tensors)),
                  "embedded_chat_template_sha256": metadata.get("chat_template_sha256"),
                  "harness_chat_template_sha256": hashlib.sha256(TEMPLATE.encode()).hexdigest()}
    rows = {"llama-ar": llama_config(w, eng, port, "ar", alias="qwen4", ctx=ctx)}
    for key, depth in (("llama-mtp", None), ("llama-mtp-n1", 1)):
        if not bundled and not w["gguf_mtp"].is_file():
            rows[key] = invalid(f"no bundled MTP or separate head at {w['gguf_mtp']}")
        else:
            rows[key] = llama_config(w, eng, port, "mtp", bundled=bundled, alias="qwen4",
                                     draft_max=depth, ctx=ctx)
    rows["llama-dflash"] = dflash
    for spec in rows.values():
        if "unsupported" not in spec:
            spec["gguf_provenance"] = provenance
    return rows


def qwen4_mlx_dflash(w, eng, port, target):
    """Mirror mlx-vlm 0.8.5's DFlash2Config and validate_dflash_target without importing MLX."""
    draft = w["vlm_dflash"] if w["vlm_dflash"].is_dir() else w["dflash"]
    try:
        cfg = json.loads((draft / "config.json").read_text())
        if "DFlash2DraftModel" not in cfg["architectures"]:
            raise ValueError("expected DFlash2DraftModel")
        taps = cfg["dflash_config"]["target_layer_ids"]
        depth = cfg["dflash_config"].get("num_target_layers") or cfg.get("num_target_layers")
        if (cfg["hidden_size"] != target["hidden_size"] or cfg["vocab_size"] != target["vocab_size"]
                or depth not in (None, target["num_hidden_layers"]) or not taps
                or taps != sorted(set(taps)) or min(taps) < 0 or max(taps) >= target["num_hidden_layers"]):
            return {"unsupported": "mlx-vlm 0.8.5 validate_dflash_target: incompatible hidden size, "
                                   "vocabulary, target depth or layer indices"}
        if cfg.get("is_causal"):
            return {"unsupported": (
                "mlx-vlm 0.8.5 speculative/drafters/dflash2/config.py DFlash2Config.validate "
                f"rejects is_causal=true in {draft.name}/config.json. validate_dflash_target "
                f"matches hidden={cfg['hidden_size']}, vocab={cfg['vocab_size']}, taps={taps} "
                f"within {target['num_hidden_layers']} layers. Qwen4 inherits qwen3_5 cache rollback.")}
        if not (draft / "model.safetensors").is_file():
            return invalid(f"missing DFlash2 weights at {draft}")
    except (OSError, ValueError, TypeError, KeyError) as error:
        return invalid(error)
    return vlm_config(eng, port, w.get("vlm", w["mlx"]), "dflash", draft)


def u4_identity(target):
    identity = json.loads((target / "convert_manifest.json").read_text())["identity"]
    recipe = SOURCES["qwen4_u4_conversion"]
    if (not isinstance(identity, dict) or any(identity.get(k) != v for k, v in recipe.items())
            or identity.get("bits_for") or identity.get("imatrix_sha256")):
        raise ValueError(f"{target}: expected default u4 LeastSquares with {recipe['recipe']}")
    for key in ("source_config_sha256", "source_index_sha256"):
        if not re.fullmatch("[0-9a-f]{64}", identity.get(key, "")):
            raise ValueError(f"{target}: invalid conversion {key}")
    index = target.with_name("Qwen4-35B-A3B-BF16") / "model.safetensors.index.json"
    if index.is_file() and identity["source_index_sha256"] != sha256_file(index):
        raise ValueError(f"{target}: conversion source_index_sha256 differs from {index}")
    return identity


def qwen4_target(target):
    """A missing head silently falls back to greedy. Inspect the index without opening shards."""
    cfg = json.loads((target / "config.json").read_text())
    if cfg["model_type"] != "qwen4_moe" or cfg["text_config"]["num_hidden_layers"] != 40:
        raise ValueError(f"{target}: expected 40-layer qwen4_moe, got {cfg['model_type']}")
    index = json.loads((target / "model.safetensors.index.json").read_text())["weight_map"]
    if not isinstance(index, dict) or not index:
        raise ValueError("empty or invalid Qwen4 weight index")
    for shard in set(index.values()):
        if not (target / shard).is_file():
            raise ValueError(f"missing shard: {shard}")
    text = cfg["text_config"]
    return text, bool(text.get("mtp_num_hidden_layers") and any(k.startswith("mtp.") for k in index))


def qwen4_saragossa(target, draft, eng, port, prefix, has_mtp, ctx):
    out = {}
    for mode in ("ar", "mtp", "dflash"):
        argv = [str(eng["saragossa"]["bin"]), "serve", "--port", port, "--model", f"qwen4={target}",
                "--backend", "metal", "--engines", "1", "--max-tokens-cap", str(ctx), "--preload",
                "--speculation", "off" if mode == "ar" else mode]
        files = [target]
        if mode == "dflash":
            argv += ["--draft-model", str(draft)]
            files.append(draft)
        out[f"{prefix}-{mode}"] = {"engine": "saragossa", "model_name": "qwen4", "env": dict(SAR_ENV),
                                   "argv": argv, "files": files}
    if not has_mtp:
        out[f"{prefix}-mtp"] = invalid("no bundled MTP head")
    if not all((draft / name).is_file() for name in ("config.json", "model.safetensors")):
        out[f"{prefix}-dflash"] = invalid(f"no DFlash2 drafter at {draft}")
    return out


def qwen4_configs(w, eng, port, ctx=CTX):
    target = w["mlx"]
    view = w.get("vlm", target)
    try:
        text, has_mtp = qwen4_target(target)
        out = qwen4_saragossa(target, w["dflash"], eng, port, "sar", has_mtp, ctx)
        mlx = {"mlx-vlm-ar": vlm_config(eng, port, view, "ar"),
               "mlx-mtp": vlm_config(eng, port, view, "mtp", view) if has_mtp else invalid("no bundled MTP head"),
               "mlx-dflash": qwen4_mlx_dflash(w, eng, port, text)}
    except (OSError, ValueError, TypeError, KeyError) as error:
        out = {key: invalid(error) for key in ("sar-ar", "sar-mtp", "sar-dflash")}
        mlx = {key: invalid(error) for key in ("mlx-vlm-ar", "mlx-mtp", "mlx-dflash")}

    conversion = None
    try:
        conversion = u4_identity(w["u4"])
        _, has_mtp = qwen4_target(w["u4"])
        u4 = qwen4_saragossa(w["u4"], w["dflash"], eng, port, "sar-u4", has_mtp, ctx)
    except (OSError, ValueError, TypeError, KeyError) as error:
        u4 = {key: invalid(error) for key in ("sar-u4-ar", "sar-u4-mtp", "sar-u4-dflash")}
    if conversion:
        for spec in u4.values():
            spec["convert_identity"] = conversion
    out.update(u4)
    out.update(qwen4_llama(w, eng, port, ctx))
    out["mlx-ar"] = {"unsupported": "mlx-lm 0.32.2 has no qwen4_moe or qwen4_exp loader"}
    out.update(mlx)
    # Hash the shared shards once, retaining any separate drafter.
    for spec in out.values():
        if spec.get("engine") == "mlx-vlm":
            spec["files"][:1] = [target, view / "tokenizer.json", view / "tokenizer_config.json",
                                 view / "chat_template.jinja"]
    return out


def configs(model, w, eng, port=PORT, ctx=CTX):
    """Configurations of a model: id -> spec, or {"unsupported": reason}."""
    out = {}
    p = str(port)
    if model == QWEN4:
        return qwen4_configs(w, eng, p, ctx)

    def sar(mode, depth=2):
        env = dict(SAR_ENV, SARAGOSSA_RUST_MTP_DECODE="0" if mode == "ar" else "1")
        if mode == "mtp":
            env["SARAGOSSA_RUST_MTP_MAX_DRAFT"] = str(depth)
        if mode == "dflash":
            env["SARAGOSSA_RUST_DFLASH_DRAFT_DIR"] = str(w["dflash"])
        if mode != "ar" and w["mtp_sidecar"]:
            env["SARAGOSSA_RUST_MTP_SIDECAR"] = str(w["mtp_sidecar"])
        return {"engine": "saragossa", "env": env, "model_name": "qwen38",
                "argv": [str(eng["saragossa"]["bin"]), "serve", "--port", p,
                         "--model", f"qwen38={w['mlx']}", "--preload"],
                "files": [w["mlx"]] + ([w["dflash"]] if mode == "dflash" else [])
                + ([w["mtp_sidecar"]] if mode != "ar" and w["mtp_sidecar"] else [])}
    for mode in ("ar", "mtp", "dflash"):
        out[f"sar-{mode}"] = sar(mode)
    for depth in (3, 4):     # general verifier (outside the fused D2)
        out[f"sar-mtp{depth}"] = sar("mtp", depth)

    if w["gguf"]:
        for mode in ("ar", "mtp", "dflash"):
            out[f"llama-{mode}"] = llama_config(w, eng, p, mode, ctx=ctx, draft_max=1 if mode == "mtp" else 3)
        # Ollama persists num_ctx in the model. Keep the existing 20k tag for short runs.
        tag = f"bench-{model}" if ctx == 20480 else f"bench-{model}-{ctx}"
        out["ollama-ar"] = {"engine": "ollama", "model_name": tag, "gguf": str(w["gguf"]),
                            "argv": [str(eng["ollama"]["bin"]), "serve"], "files": [w["gguf"]],
                            "env": {"OLLAMA_HOST": f"127.0.0.1:{port}",
                                    "OLLAMA_MODELS": str(eng["ollama"]["bin"].parents[1] / "models"),
                                    "HOME": str(eng["ollama"]["bin"].parents[1] / "home"),
                                    "OLLAMA_FLASH_ATTENTION": "1", "OLLAMA_KV_CACHE_TYPE": "f16",
                                    "OLLAMA_NUM_PARALLEL": "1", "OLLAMA_MAX_LOADED_MODELS": "1",
                                    "OLLAMA_KEEP_ALIVE": "-1", "OLLAMA_CONTEXT_LENGTH": str(ctx),
                                    "OLLAMA_NO_CLOUD": "1", "OLLAMA_NOPRUNE": "1",
                                    "OLLAMA_LOAD_TIMEOUT": "30m"}}
    else:
        for c in ("llama-ar", "llama-mtp", "llama-dflash", "ollama-ar"):
            out[c] = {"unsupported": "no local GGUF for this model (nothing downloaded)"}

    llmd_ckpt = w["nvfp4"] or w["bf16"]
    if llmd_ckpt:
        frac = ["--gpu-memory-fraction=0.5", "--cache-memory-fraction=0.5"] if w["nvfp4"] else \
            ["--gpu-memory-fraction=0.85", "--cache-memory-fraction=0.3"]
        for mode in ("ar", "native"):
            argv = [str(eng["llmd"]["bin"]), f"--model={llmd_ckpt}", f"--listen=127.0.0.1:{port}",
                    "--batch-size=1", f"--max-context-len={ctx}", "--model-name=qwen38", "--top-k=1",
                    "--token-batch-size=2048", "--prefill-chunk-size=2048", *frac]
            if mode == "native":
                argv.append("--speculative-drafter-model=native")
            out[f"llmd-{mode}"] = {"engine": "llmd", "env": {}, "model_name": "qwen38",
                                   "argv": argv, "files": [llmd_ckpt]}
    else:
        out["llmd-ar"] = out["llmd-native"] = {
            "unsupported": "no local NVFP4 or BF16 checkpoint readable by llmd"}

    for mode in ("mtp", "dflash"):
        out[f"mlx-{mode}"] = vlm_config(eng, p, w["mlx"], mode, w[f"vlm_{mode}"])

    out["mlx-ar"] = {"engine": "mlx", "env": {}, "model_name": "default_model", "files": [w["mlx"]],
                     "argv": [str(eng["mlx"]["bin"]), "-I", "-m", "mlx_lm.server", "--model",
                              str(w["mlx"]), "--host", "127.0.0.1", "--port", p,
                              "--decode-concurrency", "1", "--prompt-concurrency", "1",
                              "--prompt-cache-size", "0", "--temp", "0", "--top-p", "1",
                              "--top-k", "0", "--min-p", "0", "--chat-template-args",
                              '{"enable_thinking":false}', "--prefill-step-size", "2048"]}

    base = [str(eng["mistralrs"]["bin"]), "serve", "--port", p, "--host", "127.0.0.1", "--no-ui",
            "--token-source", "none", "--max-seqs", "1", "--max-model-len", str(ctx),
            "--prefix-cache-n", "0"]
    if w["bf16"]:
        quant = ["--quant", "4"] if model.endswith("4bit") else []
        for mode, extra, files in (("ar", [], []), ("mtp", ["--mtp"], []),
                                   ("dflash", ["--mtp-model", str(w["dflash"])], [w["dflash"]])):
            out[f"mistralrs-{mode}"] = {"engine": "mistralrs", "env": {}, "model_name": None,
                                        "argv": base + ["-m", str(w["bf16"])] + quant + extra,
                                        "files": [w["bf16"]] + files}
    else:
        out["mistralrs-ar"] = {"unsupported": "mistral.rs 0.9.5 rejects the 4-bit MoE MLX "
                                              "(shape mismatch mlp.gate, tried on 19 Nov.); no local BF16"}
        out["mistralrs-mtp"] = out["mistralrs-dflash"] = {
            "unsupported": "no local BF16; mistral.rs MTP/DFlash documented for dense Qwen3.5/3.8"}
    out["mlc-ar"] = {"unsupported": "MLC-LLM: no GitHub release nor official brew "
                                    "(mlc.ai nightly wheels only)"
                                    + ("; qwen3_5_moe missing from mlc_llm/model" if "a3b" in model
                                       else "; qwen3_5 present, weights to recompile (TVM)")}
    return out


DIALECT = {
    "saragossa": {"headers": {"Authorization": "Bearer bench"}, "health": ["/health"],
                  "extra": {"chat_template_kwargs": {"enable_thinking": False}}},
    "llama": {"health": ["/health"], "extra": {"cache_prompt": False,
                                               "chat_template_kwargs": {"enable_thinking": False}}},
    "mlx": {"health": ["/v1/models"], "extra": {"chat_template_kwargs": {"enable_thinking": False}}},
    # /health returns 200 while preloading: ready only with model_ready.
    "mlx-vlm": {"health": ["/health"], "ready": lambda body: bool((body or {}).get("model_ready")),
                "extra": {"chat_template_kwargs": {"enable_thinking": False}}},
    "llmd": {"health": ["/v1/models", "/health"],
             "extra": {"chat_template_kwargs": {"enable_thinking": False}}},
    "ollama": {"health": ["/api/version"], "extra": {"reasoning_effort": "none"}},
    "mistralrs": {"health": ["/health", "/v1/models"],
                  "extra": {"enable_thinking": False,
                            "chat_template_kwargs": {"enable_thinking": False}}},
}


# --- Plan -------------------------------------------------------------------

def length_order(lengths, rep):
    """A Latin square with mirrored pairs for even sizes and half-turns for odd sizes."""
    n = len(lengths)
    if n % 2:
        shift = rep * (n // 2) % n
    else:
        # Each pair moves two places. Reversal covers the opposite parity.
        shift = (rep - rep % 2) % n
    order = list(lengths[shift:] + lengths[:shift])
    return order[::-1] if n % 2 == 0 and rep % 2 else order


def build_plan(model_order, cfgs, reps, lengths, interleave=False):
    """Interleaved entries: per model, round-robin over the configurations, order
    reversed at each repetition (A B C | C B A | A B C...), lengths rotated.

    Competitors go first; saragossa closes the campaign, built from
    origin/main at the start of its turn (decision of 19 Nov.). With
    `interleave` (saragossa binary already built), saragossa joins the same
    round-robin as the competitors: the order is counterbalanced across engines."""
    def entry(model, config, rep):
        return {"id": f"{model}|{config}|r{rep}", "model": model, "config": config,
                "rep": rep, "lengths": length_order(lengths, rep)}

    entries = []
    passes = [(m, None) for m in model_order] if interleave else \
        [(m, False) for m in model_order] + [(m, True) for m in model_order]
    for model, last in passes:
        runnable = [c for c, spec in cfgs[model].items() if "unsupported" not in spec
                    and (last is None or (spec.get("engine") == "saragossa") == last)]
        for rep in range(2 if reps is None else reps):
            order = runnable if rep % 2 == 0 else runnable[::-1]
            for i, config in enumerate(order):
                entries.append(entry(model, config, rep))
                # Leave one intervening load before a third wherever possible.
                if reps is None and rep == 1 and i:
                    entries.append({**entry(model, order[i - 1], 2), "conditional": True})
        if reps is None and runnable:
            entries.append({**entry(model, runnable[0], 2), "conditional": True})
    return entries


def nonce(*parts):
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return f"{int(digest, 16) % 10**16:016d}"


# --- Prompts (venv: model tokenizer) ----------------------------------------

def build_prompts(model_dir, source_dir, out_path, lengths):
    """Prompt of exact length (template and nonce included); run with the mlx-lm venv."""
    from transformers import AutoTokenizer  # noqa: PLC0415 (venv seulement)

    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    files = sorted(pathlib.Path(source_dir).rglob("*.rs"))
    doc = "".join(f"// {f.relative_to(source_dir)}\n{f.read_text(errors='replace')}\n"
                  for f in files)
    # The sources quote special tokens (<|im_end|>, <|image_pad|>...): tokenized
    # as such, they cut the message or pass for vision input (19 Nov.).
    doc = SPECIAL.sub("", doc)
    if pathlib.Path(out_path).stem == QWEN4:
        # serve tokenizes user data separately from controls such as <think>.
        for token in tok.get_added_vocab():
            if not SPECIAL.fullmatch(token):
                doc = doc.replace(token, "")

    def count(chars):
        content = NONCE_LINE.format(nonce="0" * 16) + doc[:chars] + INSTRUCTION
        ids = tok.apply_chat_template([{"role": "user", "content": content}], tokenize=True,
                                      add_generation_prompt=True, enable_thinking=False)
        if hasattr(ids, "keys"):          # BatchEncoding depending on the transformers version
            ids = ids["input_ids"]
        return len(ids), content

    prompts = {}
    for target in lengths:
        lo, hi = 0, min(len(doc), target * 8)
        while lo < hi:                       # largest prefix <= target
            mid = (lo + hi + 1) // 2
            if count(mid)[0] <= target:
                lo = mid
            else:
                hi = mid - 1
        n, content = count(lo)
        prompts[str(target)] = {"content": content, "prompt_tokens": n,
                                "sha256": hashlib.sha256(content.encode()).hexdigest()}
    pathlib.Path(out_path).write_text(json.dumps(prompts))


SPECIAL = re.compile(r"<\|[^|<>\s]{1,40}\|>")


def content_with_nonce(prompt, value):
    placeholder = NONCE_LINE.format(nonce="0" * 16)
    return NONCE_LINE.format(nonce=value) + prompt["content"][len(placeholder):]


def prompt_fingerprints(path, lengths):
    """Recompute hashes from the text sent to the server, including for cached prompts."""
    prompts = json.loads(path.read_text())
    if set(prompts) != set(map(str, lengths)):
        raise ValueError(f"{path}: prompt lengths differ from the plan, use a fresh run directory")
    result = {}
    for key, prompt in prompts.items():
        digest = hashlib.sha256(prompt["content"].encode()).hexdigest()
        n = prompt["prompt_tokens"]
        if digest != prompt["sha256"] or type(n) is not int or not 0 < n <= int(key):
            raise ValueError(f"{path}: invalid prompt fingerprint for {key}")
        result[key] = {"prompt_tokens": n, "sha256": digest}
    return result


def import_prompts(source, target, lengths, fingerprints):
    tmp = target.with_suffix(".json.tmp")
    try:
        tmp.write_bytes(source.read_bytes())
        if prompt_fingerprints(tmp, lengths) != fingerprints:
            raise ValueError(f"{target.stem}: source prompts changed during import")
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)


# --- Environment and freeze -------------------------------------------------

def sh(*argv, timeout=30):
    try:
        out = subprocess.run(list(map(str, argv)), capture_output=True, text=True, timeout=timeout)
        return (out.stdout + out.stderr).strip()
    except (OSError, subprocess.SubprocessError) as error:
        return f"error: {error}"


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def binary_commit(binary, expected=None):
    """Read the --version --verbose marker without executing the supplied binary."""
    revisions = set(re.findall(rb"SARAGOSSA_GIT_SHA=([0-9a-f]{40})\n", binary.read_bytes()))
    if len(revisions) != 1:
        raise ValueError("no unique clean embedded Git revision in --saragossa-bin, rebuild from a clean checkout")
    actual = revisions.pop().decode("ascii")
    if expected is not None and (not re.fullmatch("[0-9a-f]{7,40}", expected) or not actual.startswith(expected)):
        raise ValueError(f"--saragossa-commit {expected} does not match binary {actual}")
    return actual


def write_freeze(path, freeze):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(sanitize(freeze, path.parent), indent=1))
    tmp.replace(path)


def read_freeze(path):
    """Restore local arguments and hash keys, including paths in --model=... arguments."""
    home = str(pathlib.Path.home())

    def restore(text):
        if text == "~":
            return home
        return text.replace("~/", home + "/").replace("$REPO", str(REPO)).replace("$RUN_DIR", str(path.parent))

    return map_strings(json.loads(path.read_text()), restore)


def weight_files(path):
    path = pathlib.Path(path)
    candidates = [path] if path.is_file() else path.rglob("*")
    return sorted(p for p in candidates if p.is_file() and not p.name.startswith(".")
                  and ".cache" not in p.relative_to(path.parent).parts
                  and "__pycache__" not in p.parts and p.suffix != ".pyc")


def hash_weights(paths, cache_path):
    """SHA-256 of each file, in parallel (hashlib releases the GIL), cached by (size, mtime)."""
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    files = sorted({f for p in paths for f in weight_files(p)})
    todo = [f for f in files if cache.get(str(f), {}).get("key") != [f.stat().st_size,
                                                                       f.stat().st_mtime]]
    lock = threading.Lock()

    def work(chunk):
        for f in chunk:
            value = sha256_file(f)
            with lock:
                cache[str(f)] = {"key": [f.stat().st_size, f.stat().st_mtime], "sha256": value}
    threads = [threading.Thread(target=work, args=(todo[i::6],)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    cache_path.write_text(json.dumps(cache))
    return {str(f): {"bytes": f.stat().st_size, "sha256": cache[str(f)]["sha256"]} for f in files}


def engine_version(name, spec, dry_run=False):
    binary = spec["bin"]
    if name == "saragossa":
        return "commit recorded at build time (saragossa turn)"
    if not binary.is_file():
        return "absent"
    if name in ("mlx", "mlx-vlm"):
        pkg = "mlx-lm" if name == "mlx" else "mlx-vlm"
        return sh(binary, "-I", "-B", "-c", "import importlib.metadata as m;"
                  f"print('{pkg}', m.version('{pkg}'), 'mlx', m.version('mlx'), "
                  "'transformers', m.version('transformers'))")
    if dry_run:
        # Even --version can initialize the Metal backend.
        return "not executed (dry-run)"
    if name == "llmd":
        return re.sub(r".*/llmd/v([^/]+)/.*", r"llmd \1", binary.read_text(), flags=re.S)
    lines = sh(binary, "--version").splitlines()
    return next((l for l in lines if "version" in l and "Warning: could not" not in l), lines[-1])


def machine():
    return {"model": sh("sysctl", "-n", "hw.model"),
            "cpu": sh("sysctl", "-n", "machdep.cpu.brand_string"),
            "memsize": sh("sysctl", "-n", "hw.memsize"),
            "macos": sh("sw_vers"), "kernel": platform.release(),
            "power": sensors.power_state()}


# --- Measurement gates ------------------------------------------------------

def descendants(pid):
    found, frontier = [], [pid]
    while frontier:
        out = sh("pgrep", "-P", frontier.pop())
        kids = [int(x) for x in out.split() if x.isdigit()]
        found += kids
        frontier += kids
    return found


def identity(pid):
    """Start time and command of the PID; empty if the process no longer exists."""
    return sh("ps", "-o", "lstart=,command=", "-p", pid)


def busy_processes(own):
    out = sh("ps", "-A", "-o", "pid=,pcpu=,comm=")
    busy = []
    for line in out.splitlines():
        parts = line.split(None, 2)
        if len(parts) == 3 and parts[1].replace(".", "", 1).replace(",", "", 1).isdigit():
            pid, cpu = int(parts[0]), float(parts[1].replace(",", "."))
            if cpu > CPU_MAX and pid not in own:
                busy.append({"pid": pid, "cpu": cpu, "comm": parts[2][-60:]})
    return busy


def memory_pressure():
    level = sh("sysctl", "-n", "kern.memorystatus_vm_pressure_level")
    return {"1": "normal", "2": "warn", "4": "critical"}.get(level, level)


def gate(own, log):
    """Waits for loadavg < 2 and no foreign process above 50 % CPU, without limit."""
    start, last = time.monotonic(), 0
    while True:
        load = os.getloadavg()
        busy = busy_processes(own)
        if load[0] < LOAD_MAX and not busy:
            return {"gate_wait_s": round(time.monotonic() - start, 1), "loadavg": load,
                    "thermal": sensors.thermal(), "memory_pressure": memory_pressure()}
        if time.monotonic() - last > 600:
            log(f"waiting for a quiet machine: loadavg {load[0]:.2f}, busy {busy[:3]}")
            last = time.monotonic()
        time.sleep(15)


def missing_sensor_floor(floor_s, max_s):
    return min(max(floor_s, COOLDOWN_MISSING_S), max_s)


def missing_sensors(sample, pressure):
    missing = []
    if any(sample.get(key) is None for key in ("cpu_temp_c", "gpu_temp_c")):
        missing.append("macmon CPU/GPU temperatures")
    if pressure is None:
        missing.append("thermal pressure")
    return missing


def warn_missing_sensors(log, missing, settings):
    wait = missing_sensor_floor(*settings[:2])
    log(f"WARNING: {', '.join(missing)} unavailable. Cooldown falls back to a "
        f"{wait} s wait only if no complete sample arrives.")


def cooldown(floor_s=0, max_s=COOLDOWN_MAX_S, target_c=COOLDOWN_C):
    """Wait for two cool samples, a missing-sensor fallback or the ceiling."""
    start = time.monotonic()
    fallback = missing_sensor_floor(floor_s, max_s)
    seen_valid = False
    streak = 0
    # Allow a pair even when the requested floor and ceiling coincide.
    if floor_s > 5:
        time.sleep(floor_s - 5)
    while True:
        sample = sensors.soc_sensors()
        pressure = sensors.thermal_pressure()
        temps = [sample.get(key) for key in ("gpu_temp_c", "cpu_temp_c")]
        elapsed = time.monotonic() - start
        valid = None not in temps and pressure is not None
        seen_valid = seen_valid or valid
        cool = valid and pressure == 0 and max(temps) <= target_c
        streak = streak + 1 if cool else 0
        if streak >= 2 and elapsed >= floor_s:
            reason = "stable"
            break
        # A later sensor gap cannot shorten the wait after a hot reading.
        deadline = max_s if seen_valid else fallback
        if elapsed >= deadline:
            if max_s == 0 and streak == 1:
                continue  # Zero wait still requires a second, independent sample.
            reason = "timeout" if seen_valid else "missing_sensor"
            break
        time.sleep(min(5, deadline - elapsed))
    return {"waited_s": round(elapsed, 1), "pressure": pressure, "reason": reason, **sample}


# --- Server -----------------------------------------------------------------

class Server:
    """Engine launched here, in the GPU lock's process group (no setsid)."""

    def __init__(self, spec, log_path):
        env = {k: os.environ[k] for k in ("PATH", "HOME", "TMPDIR", "USER") if k in os.environ}
        env.update({"LANG": "en_US.UTF-8", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
        env.update(spec["env"])
        if "HOME" in spec["env"]:
            pathlib.Path(spec["env"]["HOME"]).mkdir(parents=True, exist_ok=True)
        self.spec, self.env = spec, env
        self.log = open(log_path, "ab")
        argv = sanitize(spec["argv"], log_path.parent.parent)
        self.log.write(f"campaign-launch: {argv}\n".encode())
        self.log.flush()
        self.proc = subprocess.Popen(spec["argv"], env=env, stdout=self.log,
                                     stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)

    def pids(self):
        return {self.proc.pid, *descendants(self.proc.pid)}

    def wait_ready(self, port, timeout_s):
        dialect = DIALECT[self.spec["engine"]]
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                return False
            for path in dialect["health"]:
                try:
                    status, body = client.http_json("127.0.0.1", port, "GET", path,
                                                    headers=dialect.get("headers"), timeout=5)
                    if status == 200 and dialect.get("ready", lambda _: True)(body):
                        return True
                except OSError:
                    pass
            time.sleep(1)
        return False

    def stop(self):
        """SIGTERM then SIGKILL to the engine and its descendants; true if everything is gone."""
        tree = {pid: identity(pid) for pid in descendants(self.proc.pid)}
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=30)
        for pid, ident in tree.items():
            if ident and identity(pid) == ident:   # PID recycled while waiting: do not kill
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        self.log.close()
        time.sleep(1)
        return all(not ident or identity(pid) != ident for pid, ident in tree.items())


def prepare_ollama(spec, port, log):
    """Creates the Ollama model from the local GGUF (Modelfile, no download), once."""
    status, body = client.http_json("127.0.0.1", port, "GET", "/api/tags", timeout=30)
    if status == 200 and any(m.get("name", "").split(":")[0] == spec["model_name"]
                             for m in (body or {}).get("models", [])):
        return True
    modelfile = pathlib.Path(spec["env"]["OLLAMA_MODELS"]).parent / f"Modelfile-{spec['model_name']}"
    modelfile.parent.mkdir(parents=True, exist_ok=True)
    ctx = spec["env"]["OLLAMA_CONTEXT_LENGTH"]
    modelfile.write_text(f"FROM {spec['gguf']}\nPARAMETER num_ctx {ctx}\nPARAMETER num_gpu 999\n"
                         "PARAMETER temperature 0\n")
    out = subprocess.run([spec["argv"][0], "create", spec["model_name"], "-f", str(modelfile)],
                         env={**os.environ, **spec["env"]}, capture_output=True, text=True,
                         timeout=7200)
    log(f"ollama create rc={out.returncode} {out.stdout[-300:]} {out.stderr[-500:]}")
    return out.returncode == 0


def request_body(spec, model_name, content, max_tokens):
    body = {"model": model_name, "messages": [{"role": "user", "content": content}],
            "stream": True, "max_tokens": max_tokens, "temperature": 0.0, "top_p": 1.0,
            "stream_options": {"include_usage": True}}
    body.update(DIALECT[spec["engine"]]["extra"])
    return body


def harness_sha256(engine):
    """Fingerprint the wire request with fixed placeholders for run-specific values."""
    dialect = DIALECT[engine]
    request = {"body": request_body({"engine": engine}, "model", "content", MAX_TOKENS),
               "extra": dialect["extra"], "headers": dialect.get("headers")}
    return hashlib.sha256(json.dumps(request, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def integrity(record, expected_prompt_tokens):
    """Usable output: complete stream, tokens produced, no error."""
    usage = record.get("usage") or {}
    produced = usage.get("completion_tokens")
    reasons = []
    if record.get("status") != client.OK:
        reasons.append(f"status {record.get('status')}")
    if record.get("stream_error") or record.get("error_body"):
        reasons.append("error in the response")
    if usage.get("prompt_tokens") != expected_prompt_tokens:
        reasons.append("prompt token count mismatch")
    if not (produced or record.get("content") or record.get("reasoning")):
        reasons.append("no token produced")
    return {"ok": not reasons, "reasons": reasons, "completion_tokens": produced,
            "prompt_tokens_reported": usage.get("prompt_tokens"),
            "prompt_tokens_expected": expected_prompt_tokens,
            "output_chars": len(record.get("content", "")) + len(record.get("reasoning", ""))}


def headline_metrics(record):
    """Keep client and engine rates separate so a pair always uses the same clock."""
    events = [e["t_ns"] for e in record.get("events", [])
              if e.get("content_chars") or e.get("reasoning_chars")]
    usage, timings = record.get("usage") or {}, record.get("timings") or {}
    metrics = {}
    if events and events[0] > 0:
        metrics["ttft_s"] = events[0] / 1e9
        if usage.get("prompt_tokens"):
            metrics["prefill_tok_s"] = usage["prompt_tokens"] / metrics["ttft_s"]
        if events[-1] > events[0] and (usage.get("completion_tokens") or 0) > 1:
            metrics["decode_tok_s"] = (usage["completion_tokens"] - 1) * 1e9 / (events[-1] - events[0])
    for metric, rate, count, duration in (
            ("prefill_tok_s", "prompt_per_second", "prompt_tokens", "prefill_ms"),
            ("decode_tok_s", "predicted_per_second", "decode_tokens", "decode_ms")):
        value = timings.get(rate)
        if timings.get(count) and timings.get(duration):
            value = timings[count] * 1000 / timings[duration]
        if isinstance(value, (int, float)) and math.isfinite(value) and value > 0:
            metrics["engine_" + metric] = value
    return metrics


def completed(rows):
    return {r["entry"]: r for r in rows if r["kind"] == "entry_done" and r["status"] not in RETRY}


def repeat_decision(entry, rows, threshold):
    """Decide once, after both earlier entries have closed. Ignore abandoned attempts."""
    prefix = f"{entry['model']}|{entry['config']}|r"
    ids = [prefix + str(i) for i in range(2)]
    done = completed(rows)
    if not all(key in done for key in ids):
        return None  # retryable entry, defer until resume
    samples = {(r["entry"], r["prompt_len"]): headline_metrics(r["record"])
               for r in rows if r["kind"] == "measure" and r["entry"] in ids
               and done[r["entry"]]["status"] == "ok" and r["attempt"] == done[r["entry"]]["attempt"]
               and r["integrity"]["ok"]}
    triggers = [{"entry": key, "reason": flag} for key in ids for flag in COOLDOWN_FLAGS
                if done[key].get(flag)]
    unavailable = []
    for length in entry["lengths"]:
        missing = [key for key in ids if (key, length) not in samples]
        if len(missing) == 1:
            triggers.append({"length": length, "missing_entry": missing[0]})
        a, b = (samples.get((key, length), {}) for key in ids)
        for name in ("prefill_tok_s", "decode_tok_s", "ttft_s"):
            native = "engine_" + name
            metric = native if native in a and native in b else name
            if metric not in a or metric not in b:
                unavailable.append([length, metric])
                if not missing and any(metric in s or native in s for s in (a, b)):
                    triggers.append({"length": length, "metric": metric, "reason": "incomplete pair"})
                continue
            low, high = sorted((a[metric], b[metric]))
            limit = low * (1 + threshold / 100)
            if high > limit and not math.isclose(high, limit, rel_tol=1e-12):
                triggers.append({"length": length, "metric": metric, "values": [a[metric], b[metric]]})
    return {"kind": "repeat_decision", "entry": entry["id"], "model": entry["model"],
            "config": entry["config"], "threshold_pct": threshold, "run": bool(triggers),
            "triggers": triggers, "unavailable": unavailable}


class Watchdog(Exception):
    pass


def entry_metadata(entry, engine, rows):
    entry_id = entry["id"]
    attempt = sum(1 for r in rows if r.get("entry") == entry_id and r["kind"] == "entry_start")
    meta = {"entry": entry_id, "attempt": attempt, "model": entry["model"],
            "config": entry["config"], "engine": engine, "rep": entry["rep"]}
    # The parent journals the gate immediately before launching this attempt.
    if rows and rows[-1].get("before") == entry_id:
        for flag in COOLDOWN_FLAGS:
            if rows[-1].get(flag):
                meta[flag] = True
    return meta


def run_entry(run_dir, entry_id):
    """One entry, under the GPU lock: load, warm-up, measurements, shutdown."""
    freeze = read_freeze(run_dir / "freeze.json")
    entry = next(e for e in freeze["plan"] if e["id"] == entry_id)
    spec = freeze["configs"][entry["model"]][entry["config"]]
    prompts = json.loads((run_dir / "prompts" / f"{entry['model']}.json").read_text())
    journal = Journal(run_dir)
    meta = entry_metadata(entry, spec["engine"], journal.rows())
    attempt = meta["attempt"]
    log_dir = run_dir / "logs"
    log_dir.mkdir(exist_ok=True)
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", entry_id)
    server_log = log_dir / f"{safe}-a{attempt}.log"

    def log(message):
        print(f"[{time.strftime('%H:%M:%S')}] {entry_id}: {message}", flush=True)

    def on_alarm(*_):
        raise Watchdog("timeout exceeded")

    def on_term(signum, _):
        raise SystemExit(f"signal {signum}")
    signal.signal(signal.SIGALRM, on_alarm)
    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGHUP, on_term)

    journal.write({"kind": "entry_start", **meta, "time": time.time(),
                   "power": sensors.power_state()})
    sensors.validate_power(sensors.power_state())
    if not wait_port_free(PORT, 300):
        journal.write({"kind": "entry_done", **meta, "status": "port_busy"})
        return 1
    server, status = None, "ok"
    try:
        t0 = time.monotonic()
        signal.alarm(LOAD_TIMEOUT_S + 60)
        server = Server(spec, server_log)
        ready = server.wait_ready(PORT, LOAD_TIMEOUT_S)
        model_name = spec.get("model_name")
        if ready and spec["engine"] == "ollama":
            ready = prepare_ollama(spec, PORT, log)
            if ready:
                st, _ = client.http_json("127.0.0.1", PORT, "POST", "/api/generate",
                                         body={"model": model_name, "keep_alive": -1},
                                         timeout=LOAD_TIMEOUT_S)
                ready = st == 200
        if ready and model_name is None:
            st, body = client.http_json("127.0.0.1", PORT, "GET", "/v1/models", timeout=30)
            model_name = ((body or {}).get("data") or [{}])[0].get("id")
            ready = st == 200 and model_name is not None
        signal.alarm(0)
        journal.write({"kind": "load", **meta, "ready": ready, "load_s": round(time.monotonic() - t0, 1),
                       "model_name": model_name, "log": str(server_log.relative_to(run_dir))})
        if not ready:
            status = "load_failed"
            return 1
        headers = DIALECT[spec["engine"]].get("headers")
        signal.alarm(REQUEST_DEADLINE_S + 60)
        shortest = prompts[str(min(map(int, prompts)))]
        warm = client.chat_stream("127.0.0.1", PORT, request_body(
            spec, model_name, content_with_nonce(shortest, nonce("warmup", entry_id, attempt)),
            WARMUP_TOKENS), headers=headers, deadline_s=REQUEST_DEADLINE_S)
        signal.alarm(0)
        journal.write({"kind": "warmup", **meta, "status": warm.get("status"),
                       "t_end_ns": warm.get("t_end_ns"), "usage": warm.get("usage"),
                       "error": warm.get("error") or warm.get("error_body")})
        for length in entry["lengths"]:
            prompt = prompts[str(length)]
            own = server.pids() | {os.getpid(), os.getppid()}
            state = gate(own, log)
            body = request_body(spec, model_name, content_with_nonce(
                prompt, nonce(entry_id, length)), MAX_TOKENS)
            signal.alarm(REQUEST_DEADLINE_S + 60)
            record = client.chat_stream("127.0.0.1", PORT, body, headers=headers,
                                        deadline_s=REQUEST_DEADLINE_S)
            signal.alarm(0)
            check = integrity(record, prompt["prompt_tokens"])
            journal.write({"kind": "measure", **meta, "prompt_len": length, "before": state,
                           "after": {"thermal": sensors.thermal(),
                                     "memory_pressure": memory_pressure(),
                                     "loadavg": os.getloadavg()},
                           "integrity": check, "record": record})
            log(f"{length} tokens: {'OK' if check['ok'] else check['reasons']} "
                f"({record['t_end_ns'] / 1e9:.1f} s)")
            if server.proc.poll() is not None:
                status = "crash"
                return 1
        return 0
    except Watchdog:
        status = "watchdog"
        return 1
    except BaseException:
        status = "interrupted"         # replayed on resume
        raise
    finally:
        signal.alarm(0)
        gone = server.stop() if server else True
        journal.write({"kind": "entry_done", **meta, "status": status, "server_gone": gone,
                       "time": time.time()})


# --- Journal ----------------------------------------------------------------

class Journal:
    def __init__(self, run_dir):
        self.path = pathlib.Path(run_dir) / "journal.jsonl"

    def rows(self, *, repair_tail=False):
        return read_results(self.path, repair_tail=repair_tail) if self.path.exists() else []

    def write(self, row):
        if self.path.exists() and self.path.stat().st_size:
            with open(self.path, "rb") as handle:
                handle.seek(-1, os.SEEK_END)
                if handle.read(1) != b"\n":
                    self.rows(repair_tail=True)
        with open(self.path, "ab") as handle:
            handle.write(json.dumps(sanitize(row, self.path.parent)).encode() + b"\n")
            handle.flush()
            os.fsync(handle.fileno())


# --- Reuse of completed competitor entries ----------------------------------

def row_weights(freeze, spec):
    """Include every file under a checkpoint, but no unrelated engine's files."""
    result = {}
    for path in spec["files"]:
        files = {f: meta for f, meta in freeze["weights_sha256"].items()
                 if f == path or f.startswith(path + "/")}
        if not files or any(not re.fullmatch("[0-9a-f]{64}", v["sha256"]) for v in files.values()):
            raise ValueError(f"missing weight hashes for {path}")
        result.update(files)
    if not result:
        raise ValueError("empty weight manifest")
    return result


def check_reuse_identity(old, new, model, config, dry_run, accept_legacy_harness=False):
    """Validate all identities and return whether the missing-hash exception was used."""
    spec = new["configs"][model][config]
    previous = old["configs"][model][config]
    engine = spec["engine"]
    if previous != spec:
        raise ValueError(f"{model}/{config}: launch settings or input paths differ")
    a, b = old["engines"][engine], new["engines"][engine]
    legacy = "harness_sha256" not in a
    if legacy and not accept_legacy_harness:
        raise ValueError(f"{model}/{config}: {engine} has no harness_sha256 in the previous freeze. "
                         "Review the old request settings before using --accept-legacy-harness")
    if not b.get("harness_sha256") or (not legacy and a["harness_sha256"] != b["harness_sha256"]):
        raise ValueError(f"{model}/{config}: {engine} request body or headers differ")
    for key in ("bin", "sha256", "source", "settings_source", "version"):
        if dry_run and key == "version" and b[key] == "not executed (dry-run)":
            continue
        if not a[key] or a[key] != b[key]:
            raise ValueError(f"{model}/{config}: {engine} {key} differs")
    if not re.fullmatch("[0-9a-f]{64}", a["sha256"]):
        raise ValueError(f"{engine}: invalid binary hash")
    weights = row_weights(old, previous)
    if not dry_run and weights != row_weights(new, spec):
        raise ValueError(f"{model}/{config}: model, template or drafter hashes differ")
    return legacy


def reuse_plan(entries):
    """Request order may change. IDs still determine nonces and conditional repeat decisions."""
    cells, ids = {}, set()
    for entry in entries:
        if entry["id"] in ids or not entry["lengths"]:
            raise ValueError(f"{entry['id']}: duplicate or empty entry")
        ids.add(entry["id"])
        for length in entry["lengths"]:
            key = (entry["config"], entry["model"], length, entry["rep"])
            if key in cells:
                raise ValueError(f"duplicate measurement in plan: {key}")
            cells[key] = (entry["id"], entry.get("conditional", False))
    return cells


def reuse_rows(old, entries, rows):
    """Copy only successful final attempts, retaining their raw records and decisions."""
    def comparable(decision):
        # A previous import can have kept the source plan's order of diagnostics.
        fields = dict(decision)
        for key in ("triggers", "unavailable"):
            if isinstance(fields.get(key), list):
                fields[key] = sorted(fields[key], key=lambda item: json.dumps(item, sort_keys=True))
        return fields

    done = completed(rows)
    selected = []
    for entry in entries:
        key, model, config = entry["id"], entry["model"], entry["config"]
        if entry.get("conditional"):
            decision = repeat_decision(entry, rows, old["protocol"]["repeat_threshold_pct"])
            recorded = [r for r in rows if r["kind"] == "repeat_decision" and r["entry"] == key]
            if not decision or len(recorded) != 1:
                raise ValueError(f"{key}: missing or duplicate repeat decision")
            if comparable(decision) != comparable({k: recorded[0].get(k) for k in decision}):
                raise ValueError(f"{key}: inconsistent repeat decision")
            selected.append(decision)
            if not decision["run"]:
                if key in done:
                    raise ValueError(f"{key}: unexpected third repeat")
                continue
        if key not in done or done[key]["status"] != "ok":
            raise ValueError(f"{key}: no successful final attempt")
        attempt = done[key]["attempt"]
        final = [r for r in rows if r.get("entry") == key and r.get("attempt") == attempt
                 and r["kind"] in ("entry_start", "load", "warmup", "measure", "entry_done")]
        kinds = ["entry_start", "load", "warmup"] + ["measure"] * len(entry["lengths"]) + ["entry_done"]
        if [r["kind"] for r in final] != kinds or not final[1]["ready"] or final[2]["status"] != client.OK:
            raise ValueError(f"{key}: incomplete entry or failed warmup")
        engine = old["configs"][model][config]["engine"]
        if any((r["model"], r["config"], r["rep"], r["engine"]) != (model, config, entry["rep"], engine)
               for r in final):
            raise ValueError(f"{key}: journal metadata differs from plan")
        remaining = set(entry["lengths"])
        for row in final[3:-1]:
            length = row["prompt_len"]
            if length not in remaining:
                raise ValueError(f"{key}: duplicate or unexpected measurement at {length}")
            remaining.remove(length)
            expected = old["prompts"][model][str(length)]["prompt_tokens"]
            check = integrity(row["record"], expected)
            if not check["ok"] or row["integrity"] != check:
                raise ValueError(f"{key}: invalid measurement at {length}")
        selected.extend(final)
    return selected


def check_reuse_models(old, models):
    available = old.get("models", old["configs"])
    for model in models:
        if model not in available or model not in old["configs"] or model not in old["prompts"]:
            raise ValueError(f"model {model} not in previous run")


def reuse_snapshot(run_dir, freeze, previous, configs=None, dry_run=False, accept_legacy_harness=False):
    """Compare sanitized paths so run-local tokenizer views match across directories."""
    if previous == run_dir:
        raise ValueError("use a new run directory for --reuse")
    source = (previous / "freeze.json").read_bytes()
    old = json.loads(source)
    if "reuse" in old:
        verify_reuse(previous, old["reuse"])
    new = sanitize(freeze, run_dir)
    if dry_run:
        new = map_strings(new, lambda s: s.replace("$RUN_DIR/qwen4-mlx-dryrun", "$RUN_DIR/qwen4-mlx"))
    models = sorted({e["model"] for e in new["plan"]})
    check_reuse_models(old, models)

    def protocol(snapshot):
        settings = snapshot["protocol"]
        return {**settings, "lengths": sorted(settings["lengths"])}

    if protocol(old) != protocol(new):
        raise ValueError("protocol differs (lengths, repetitions, context, sampling or gates)")
    for key in ("model", "cpu", "memsize", "macos", "kernel"):
        if old["machine"][key] != new["machine"][key]:
            raise ValueError(f"machine {key} differs")
    for key in ("mode_raw", "low_power"):
        if old["machine"].get("power", {}).get(key) != new["machine"].get("power", {}).get(key):
            raise ValueError(f"machine power {key} differs")
    prior = {(e["model"], e["config"]) for e in old["plan"]}
    pairs = {(e["model"], e["config"]) for e in new["plan"]
             if new["configs"][e["model"]][e["config"]]["engine"] != "saragossa"
             and (e["config"] in configs if configs else (e["model"], e["config"]) in prior)}
    if not pairs or not pairs <= prior or (configs and set(configs) != {c for _, c in pairs}):
        raise ValueError("no matching competitor selection for --reuse")
    for model in models:
        path = previous / "prompts" / f"{model}.json"
        if prompt_fingerprints(path, old["protocol"]["lengths"]) != old["prompts"][model]:
            raise ValueError(f"{model}: source prompts differ from their freeze")
        if new["prompts"][model] != old["prompts"][model]:
            raise ValueError(f"{model}: prompt hashes or token counts differ")
    origin = hashlib.sha256(source).hexdigest()
    accepted = [r for r in old.get("reuse", {}).get("legacy_harness_accepted", [])
                if (r["model"], r["config"]) in pairs]
    for model, config in sorted(pairs):
        if check_reuse_identity(old, new, model, config, dry_run, accept_legacy_harness):
            engine = new["configs"][model][config]["engine"]
            accepted.append({"model": model, "config": config, "engine": engine, "reused_from": origin,
                             "old": {"repo_commit": old.get("repo_commit"), "harness_sha256": None},
                             "new": {"repo_commit": new["repo_commit"],
                                     "harness_sha256": new["engines"][engine]["harness_sha256"]}})

    def selected(plan):
        return [e for e in plan if (e["model"], e["config"]) in pairs]

    entries = selected(old["plan"])
    if reuse_plan(entries) != reuse_plan(selected(new["plan"])):
        raise ValueError("entry IDs, repetitions or measured lengths differ")
    rows = read_results(previous / "journal.jsonl", allow_truncated=False)
    imported = reuse_rows(old, entries, rows)
    lines = [json.dumps({"kind": "legacy_harness_accepted", **r}) + "\n" for r in accepted]
    log_root = previous.resolve()
    for row in imported:
        copy = {"reused_from": origin, **sanitize(row, previous)}
        if row["kind"] == "load" and row.get("log"):
            # Keep the original absolute path through subsequent imports.
            copy["log"] = str(log_root / row["log"])
        lines.append(json.dumps(copy) + "\n")
    data = "".join(lines).encode()
    freeze["reuse"] = {"freeze_sha256": origin, "candidates": [e["id"] for e in entries],
                       "entries": list(completed(imported)),
                       "legacy_harness_accepted": accepted,
                       "journal_bytes": len(data), "journal_sha256": hashlib.sha256(data).hexdigest(),
                       "weights_verified": not dry_run}
    return data


def verify_reuse(run_dir, reuse):
    """The imported prefix is immutable. A resume must never silently rerun a lost row."""
    journal = Journal(run_dir).path
    with journal.open("rb") as handle:
        digest = hashlib.sha256(handle.read(reuse["journal_bytes"])).hexdigest()
    if not reuse["weights_verified"] or digest != reuse["journal_sha256"]:
        raise ValueError("reused journal prefix missing or modified")


# --- Campaign ---------------------------------------------------------------

def build_saragossa(src, lock_env, log):
    """Detached worktree on origin/main, built under build.lock; returns (bin, commit)."""
    src = pathlib.Path(src)
    if not (src / ".git").exists():
        subprocess.run(["git", "-C", str(REPO), "worktree", "add", "--detach", str(src),
                        "origin/main"], check=True)
    if sh("git", "-C", src, "status", "--porcelain", "--untracked-files=no"):
        raise SystemExit(f"{src} modified: refusing to build a non-reproducible binary")
    subprocess.run(["git", "-C", str(src), "fetch", "-q", "origin", "main"], check=True)
    subprocess.run(["git", "-C", str(src), "checkout", "-q", "--detach", "origin/main"], check=True)
    commit = sh("git", "-C", src, "rev-parse", "HEAD")
    log(f"building saragossa {commit[:10]} under build.lock")
    subprocess.run([sys.executable, "-I", "-B", str(REPO / "tools/gpulock.py"), "run", "--owner",
                    "campagne-build", "--prio", "2", "--", "taskpolicy", "-b", "cargo", "build",
                    "--release", "--bin", "saragossa", "--manifest-path", str(src / "Cargo.toml")],
                   check=True, env={**os.environ, "GPU_LOCK": lock_env,
                                    "CARGO_BUILD_JOBS": os.environ.get("CARGO_BUILD_JOBS", "4")})
    return src / "target/release/saragossa", commit


def estimate(plan, freeze):
    """Expected duration (minutes): load + warm-up + prefill + decode + cooldown.

    NOTE: flat throughputs per family (night1, docs). Qwen4 uses the 35B estimate.
    """
    total = 0.0
    for e in plan:
        bf16 = e["model"] == "27b-bf16"
        engine = freeze["configs"][e["model"]][e["config"]]["engine"]
        load = {"mistralrs": 240 if e["model"] != "35b-a3b-4bit" else 60,
                "ollama": 90}.get(engine, 40) * (2.5 if bf16 else 1)
        prefill_tps = (350 if bf16 else 600) * (0.35 if engine == "llmd" else 1)
        decode_tps = 11 if bf16 else (30 if e["model"] == "27b-4bit" else 70)
        total += load + 15 + sum(e["lengths"]) / prefill_tps + len(e["lengths"]) * MAX_TOKENS / decode_tps
    floor, ceiling, _ = freeze["protocol"]["cooldown"]
    total += max(0, len(plan) - 1) * min(floor + 30, ceiling)
    return round(total / 60)


def check_inputs(specs, tokenizer, venv, build_later):
    """Keep design exclusions separate from failures in selected rows."""
    from weights_report import gguf_tensors

    checked = set()
    for key, spec in specs.items():
        if "unsupported" in spec:
            continue
        missing = [str(f) for f in spec["files"] if not f.exists()]
        if not (tokenizer / "tokenizer.json").is_file():
            missing.append(str(tokenizer / "tokenizer.json"))
        binaries = {venv}
        if spec["engine"] != "saragossa" or not build_later:
            binaries.add(pathlib.Path(spec["argv"][0]))
        missing.extend(str(f) for f in sorted(binaries) if not f.is_file() or not os.access(f, os.X_OK))
        if missing:
            specs[key] = invalid("missing or unusable: " + ", ".join(missing))
            continue
        try:
            if "gguf_provenance" in spec:
                # The Qwen4 target has already passed gguf_tensors.
                checked.add(spec["files"][0])
                template = tokenizer / "chat_template.jinja"
                if sha256_file(template) != spec["gguf_provenance"]["harness_chat_template_sha256"]:
                    raise ValueError(f"{template}: differs from the harness template")
            for path in spec["files"]:
                if path.suffix == ".gguf" and path not in checked:
                    gguf_tensors(path)
                    checked.add(path)
        except (OSError, ValueError, struct.error) as error:
            specs[key] = invalid(error)


def dry_run_status(freeze):
    failed = any(spec.get("preflight_error") for rows in freeze["configs"].values()
                 for spec in rows.values())
    return 2 if failed or not freeze["plan"] else 0


def main_run(args):
    run_dir = pathlib.Path(args.run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "prompts").mkdir(exist_ok=True)

    def log(message):
        print(f"[{time.strftime('%H:%M:%S')}] {sanitize(message, run_dir)}", flush=True)
    ext = pathlib.Path(args.engines_dir).resolve()
    inv = inventory(ext, *model_roots())
    models = [m for m in inv if not args.models or m in args.models]
    lengths = tuple(args.lengths)
    if not lengths or len(set(lengths)) != len(lengths) or min(lengths) <= 0 or max(lengths) + MAX_TOKENS >= CTX:
        log(f"choose distinct positive lengths below {CTX - MAX_TOKENS}")
        return 2
    if args.reps is not None and args.reps < 1:
        log("--reps must be positive")
        return 2
    if not 0 <= args.cooldown[0] <= args.cooldown[1] or args.cooldown[2] <= 0:
        log("--cooldown requires 0 <= MIN_S <= MAX_S and a positive temperature")
        return 2
    freeze_path = run_dir / "freeze.json"
    previous = pathlib.Path(args.reuse).resolve() if args.reuse else None
    if args.reuse_configs and not previous:
        log("--reuse-configs requires --reuse")
        return 2
    if args.accept_legacy_harness and not previous:
        log("--accept-legacy-harness requires --reuse")
        return 2
    if previous == run_dir:
        log("--reuse requires a different run directory")
        return 2
    if previous and not (previous / "freeze.json").is_file():
        log(f"reuse refused: missing freeze.json in {previous}")
        return 2
    if args.saragossa_bin is not None:
        sar_bin = pathlib.Path(args.saragossa_bin).resolve()
        if not sar_bin.is_file() or not os.access(sar_bin, os.X_OK):
            log(f"missing or unusable --saragossa-bin: {sar_bin}")
            return 2
        try:
            commit = binary_commit(sar_bin, args.saragossa_commit)
        except (OSError, ValueError) as error:
            log(str(error))
            return 2
    else:
        if args.saragossa_commit is not None:
            log("--saragossa-commit requires --saragossa-bin")
            return 2
        sar_bin = pathlib.Path(args.saragossa_src).resolve() / "target/release/saragossa"
        commit = "built from origin/main at saragossa's turn"

    resume = freeze_path.exists() and not args.dry_run
    if resume:
        freeze = read_freeze(freeze_path)
        try:
            if previous and sha256_file(previous / "freeze.json") != freeze.get("reuse", {}).get("freeze_sha256"):
                raise ValueError("--reuse source differs from the freeze")
            if previous:
                protocol = freeze["protocol"]
                if (sorted(lengths) != sorted(protocol["lengths"]) or args.reps != protocol["reps"]
                        or list(args.cooldown) != protocol["cooldown"] or args.interleave != protocol["interleave"]):
                    raise ValueError("--reuse protocol differs from the freeze")
                if args.reuse_configs:
                    imported = set(freeze["reuse"]["entries"])
                    if set(args.reuse_configs) != {e["config"] for e in freeze["plan"] if e["id"] in imported}:
                        raise ValueError("--reuse-configs differs from the freeze")
            if "reuse" in freeze:
                verify_reuse(run_dir, freeze["reuse"])
        except (OSError, ValueError) as error:
            log(f"resume refused: {error}")
            return 2
        sar = freeze["engines"]["saragossa"]
        if (bool(args.saragossa_bin) != sar.get("supplied", sar["source"] == "supplied with --saragossa-bin")
                or str(sar_bin) != sar["bin"] or (args.saragossa_bin and commit != sar["commit"])):
            raise SystemExit("supplied saragossa binary or revision differs from the freeze")
        log(f"resuming: existing freeze.json, plan of {len(freeze['plan'])} entries")
    else:
        # Binary built at saragossa's turn (end of campaign), unless --saragossa-bin.
        eng = engines(ext, sar_bin)
        if args.saragossa_bin:
            eng["saragossa"]["source"] = "supplied with --saragossa-bin"
        if QWEN4 in models:
            inv[QWEN4]["vlm"] = run_dir / ("qwen4-mlx-dryrun" if args.dry_run else "qwen4-mlx")
        ctx = 20480 if max(lengths) <= 16384 else CTX  # keep existing short runs comparable
        cfgs = {m: configs(m, inv[m], eng, ctx=ctx) for m in models}
        if previous:
            try:
                selected = args.models or [m for m in models if not args.configs or cfgs[m].keys() & args.configs]
                check_reuse_models(json.loads((previous / "freeze.json").read_bytes()), selected)
            except (OSError, ValueError, TypeError, KeyError) as error:
                log(f"reuse refused: {error}")
                return 2
        if args.configs:     # the order of --configs sets the round-robin order
            unknown = set(args.configs).difference(*cfgs.values())
            if unknown:
                log(f"unknown configurations for selected models: {sorted(unknown)}")
                return 2
            cfgs = {m: {c: v[c] for c in args.configs if c in v} for m, v in cfgs.items()}
        else:
            cfgs = {m: {c: x for c, x in v.items() if c not in OPT_IN_CONFIGS}
                    for m, v in cfgs.items()}
        # Keep a single copy alongside the other conversion records, including
        # in a dry run where the checkpoint fails the architecture check.
        u4_conversion = None
        for spec in cfgs.get(QWEN4, {}).values():
            if "convert_identity" in spec:
                u4_conversion = spec.pop("convert_identity")
        if args.interleave and not args.saragossa_bin:
            raise SystemExit("--interleave requires --saragossa-bin (binary built before the campaign)")
        venv = eng["mlx"]["bin"]
        env = {"PATH": os.environ["PATH"], "HOME": os.environ["HOME"],
               "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
        prompt_meta = {}
        for m in models:
            weights = inv[m]
            tokenizer = weights["mlx"]
            if not any("unsupported" not in s for s in cfgs[m].values()):
                continue
            if m == QWEN4:
                tokenizer = weights["vlm"]
                required = ("config.json", "tiktoken.model", "tokenizer_config.json")
                if (venv.is_file() and os.access(venv, os.X_OK)
                        and all((weights["mlx"] / f).is_file() for f in required)):
                    subprocess.run([str(venv), "-I", "-B", str(HERE / "campaign.py"), "_qwen4_view",
                                    str(weights["mlx"]), str(tokenizer)], check=True, env=env)
                else:
                    for key, spec in cfgs[m].items():
                        if "unsupported" not in spec:
                            cfgs[m][key] = invalid(f"missing tokenizer inputs in {weights['mlx']} or Python {venv}")
            check_inputs(cfgs[m], tokenizer, venv, not args.saragossa_bin)
            if not any("unsupported" not in s for s in cfgs[m].values()):
                continue
            target = run_dir / "prompts" / f"{m}.json"
            if previous and not target.exists():
                # Read in place until the complete import has passed validation.
                target = previous / "prompts" / target.name
            elif not target.exists():
                if not any(pathlib.Path(args.prompt_source).rglob("*.rs")):
                    log(f"no Rust prompt sources in {args.prompt_source}")
                    return 2
                log(f"prompts {m} (checkpoint tokenizer)")
                subprocess.run([str(venv), "-I", "-B", str(HERE / "campaign.py"), "_prompts",
                                str(tokenizer), str(args.prompt_source), str(target),
                                *map(str, lengths)], check=True, env=env)
            try:
                prompt_meta[m] = prompt_fingerprints(target, lengths)
            except (OSError, ValueError, TypeError, KeyError) as error:
                log(f"invalid prompts: {error}")
                return 2
        plan = build_plan(models, cfgs, args.reps, lengths, args.interleave)
        freeze = {"created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "repo_commit": sh(
                      "git", "-C", REPO, "rev-parse", "HEAD"),
                  "machine": machine(), "models": {
                      m: {k: (str(v) if v else None) for k, v in inv[m].items()} for m in models},
                  "configs": {m: {c: {k: v for k, v in s.items() if k != "files"} | {
                      "files": [str(f) for f in s.get("files", [])]} if "unsupported" not in s
                      else s for c, s in cfgs[m].items()} for m in models},
                  "prompts": prompt_meta,
                  "prompt_source": str(previous / "prompts" if previous else args.prompt_source),
                  "protocol": {"lengths": list(lengths), "reps": args.reps, "max_tokens": MAX_TOKENS,
                               "warmup_tokens": WARMUP_TOKENS, "ctx": ctx, "port": PORT,
                               "load_max": LOAD_MAX, "cpu_max_pct": CPU_MAX,
                               "cooldown": list(args.cooldown), "interleave": args.interleave,
                               "sampling": "greedy, temperature 0, top_p 1"},
                  "plan": plan}
        if args.reps is None:
            freeze["protocol"]["repeat_threshold_pct"] = REPEAT_THRESHOLD_PCT
    status = dry_run_status(freeze)
    if status and not args.dry_run:
        log("preflight failed: empty plan or invalid inputs, check --dry-run for details")
        return status
    if not resume:
        missing = missing_sensors(sensors.soc_sensors(), sensors.thermal_pressure())
        if missing:
            freeze["missing_sensors"] = missing
            warn_missing_sensors(log, missing, args.cooldown)
        versions = {n: {"bin": str(s["bin"]), "source": s["source"], "harness_sha256": harness_sha256(n),
                        "version": engine_version(n, s, args.dry_run), "settings_source": SOURCES[n],
                        "sha256": sha256_file(s["bin"]) if pathlib.Path(s["bin"]).is_file() else None}
                    for n, s in eng.items()}
        versions["saragossa"]["commit"] = commit
        versions["saragossa"]["supplied"] = bool(args.saragossa_bin)
        if args.saragossa_bin:
            versions["saragossa"]["version"] = commit
        # Provisional: the dry-run freeze always lists the conversion; a real
        # freeze keeps it only for the hashed draft it produced (below).
        if QWEN4 in models:
            versions["llama"]["qwen4_dflash_conversion"] = SOURCES["qwen4_dflash_conversion"]
        if u4_conversion:
            versions["saragossa"]["qwen4_u4_conversion"] = u4_conversion
        freeze["engines"] = versions
        if not args.dry_run:
            all_files = {f for m in models for s in cfgs[m].values() if "unsupported" not in s
                         for f in s["files"]}
            log(f"SHA-256 of weights ({len(all_files)} paths)")
            freeze["weights_sha256"] = hash_weights(all_files, run_dir / ".sha-cache.json")
            q4_file = str(inv[QWEN4]["gguf"])
            if (q4_file in freeze["weights_sha256"] and
                    freeze["weights_sha256"][q4_file]["sha256"] != SOURCES["qwen4_gguf"]["lfs_sha256"]):
                raise SystemExit("Qwen4 GGUF differs from the pinned Hugging Face revision")
            if not converted_draft(freeze["weights_sha256"], inv[QWEN4]["gguf_dflash"]):
                versions["llama"].pop("qwen4_dflash_conversion", None)
        snapshot = None
        if previous and not status:
            try:
                snapshot = reuse_snapshot(run_dir, freeze, previous, args.reuse_configs, args.dry_run,
                                          args.accept_legacy_harness)
                for model, fingerprints in prompt_meta.items():
                    target = run_dir / "prompts" / f"{model}.json"
                    if not target.exists():
                        import_prompts(previous / "prompts" / target.name, target, lengths, fingerprints)
            except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
                log(f"reuse refused: {error}")
                return 2
            log(f"reuse: {len(freeze['reuse']['entries'])} completed entries"
                + (" (weight verification pending real run)" if args.dry_run else ""))
        reused = set(freeze.get("reuse", {}).get("candidates", []))
        pending = [e for e in plan if e["id"] not in reused]
        base = [e for e in pending if not e.get("conditional")]
        freeze["estimate_min"] = estimate(base, freeze)
        freeze["estimate_all_repeats_min"] = estimate(pending, freeze)
        if args.dry_run:
            for name, v in versions.items():
                state = "ok" if v["sha256"] else (
                    "built at launch" if name == "saragossa" and not args.saragossa_bin
                    else "ABSENT")
                log(f"engine {name}: {v['version']!s:.80} ({state})")
            for m in models:
                for c, s in cfgs[m].items():
                    label = "preflight_error" if s.get("preflight_error") else "unsupported"
                    detail = f"{label}: {s['unsupported']}" if "unsupported" in s else "ok"
                    log(f"{m:13} {c:16} {detail}")
            log(f"port {PORT} free: {port_free(PORT)}; gpulock: {(REPO / 'tools/gpulock.py').exists()}")
            log(f"plan: {len(base)} entries + {len(pending) - len(base)} conditional, "
                f"{len(base) * len(lengths)} base measurements, "
                f"estimated duration ~{freeze['estimate_min'] // 60} h {freeze['estimate_min'] % 60:02d} min")
            write_freeze(run_dir / "freeze-dryrun.json", freeze)
            return status
        journal_path = Journal(run_dir).path
        if journal_path.exists():
            if snapshot is None or journal_path.read_bytes() != snapshot:
                log("journal without a matching freeze, use a fresh run directory")
                return 2
        elif snapshot is not None:
            tmp = run_dir / ".reuse.tmp"
            tmp.write_bytes(snapshot)
            tmp.replace(journal_path)
        write_freeze(freeze_path, freeze)
        log(f"freeze written: {len(base)} entries + {len(pending) - len(base)} conditional, "
            f"~{freeze['estimate_min']} min before optional repeats")

    # A single GPU lock for the whole queue: released between two entries, it let
    # other GPU jobs slip in (19 Nov.). Re-executed under gpulock.
    lock = pathlib.Path(args.gpu_lock).resolve()
    if os.environ.get("GPU_LOCK_HELD") != str(lock):
        log(f"waiting for GPU lock {lock} (priority {args.prio})")
        sys.stdout.flush()
        os.execve(sys.executable, [sys.executable, "-I", "-B", str(REPO / "tools/gpulock.py"),
                                   "run", "--owner", "campagne", "--prio", str(args.prio), "--",
                                   sys.executable, "-I", "-B", str(HERE / "campaign.py"),
                                   *sys.argv[1:]], {**os.environ, "GPU_LOCK": str(lock)})
    verify_freeze(run_dir, freeze, log)
    journal = Journal(run_dir)
    child = {"proc": None}
    flag = pathlib.Path(args.busy_flag)

    def stop_all(signum, _):
        # No wait() here: a handler that waits inside an interrupted Popen.wait
        # blocks (waitpid lock). Forward the signal; the main loop exits.
        child["stop"] = signum
        if child["proc"] is not None and child["proc"].returncode is None:
            try:
                os.kill(child["proc"].pid, signal.SIGTERM)   # the entry stops its server
            except ProcessLookupError:
                pass
        if child["proc"] is None:
            raise SystemExit(f"interrupted (signal {signum}); rerunning the same command resumes")
    signal.signal(signal.SIGTERM, stop_all)
    signal.signal(signal.SIGINT, stop_all)
    signal.signal(signal.SIGHUP, stop_all)

    flag.write_text(f"{os.getpid()} {run_dir}\n")   # other agents do not build
    try:
        return loop(args, run_dir, freeze, journal, child, log)
    finally:
        if flag.exists():
            flag.unlink()


def verify_freeze(run_dir, freeze, log):
    """Rechecks weights, prompts and engine binaries against the freeze before measuring."""
    drift = []
    files = {f for m, cs in freeze["configs"].items() for s in cs.values()
             if "unsupported" not in s for f in s["files"]}
    # The (size, mtime) cache avoids rereading unchanged weights.
    now = hash_weights(files, run_dir / ".sha-cache.json")
    for f in set(freeze["weights_sha256"]) | set(now):
        if now.get(f) != freeze["weights_sha256"].get(f):
            drift.append(f"weights {f}")
    for m, ref in freeze["prompts"].items():
        path = run_dir / "prompts" / f"{m}.json"
        try:
            cur = prompt_fingerprints(path, freeze["protocol"]["lengths"])
        except (OSError, ValueError, TypeError, KeyError):
            cur = None
        if cur != ref:
            drift.append(f"prompts {m}")
    for name, e in freeze["engines"].items():
        if "harness_sha256" in e and e["harness_sha256"] != harness_sha256(name):
            drift.append(f"request body or headers {name}")
        if (name != "saragossa" or e.get("supplied") or e.get("built")) and e["sha256"] and (
                not pathlib.Path(e["bin"]).is_file() or sha256_file(e["bin"]) != e["sha256"]):
            drift.append(f"binary {name} {e['bin']}")
    if drift:
        raise SystemExit("drift from the freeze, resume refused: " + " ; ".join(drift))
    log("freeze rechecked: weights, prompts and binaries identical")


def ensure_saragossa(args, run_dir, freeze, journal, log):
    """Builds origin/main at saragossa's first turn; commit and SHA go into freeze.json."""
    sar = freeze["engines"]["saragossa"]
    built = [r for r in journal.rows() if r["kind"] == "saragossa_build"]
    if built:
        if sha256_file(sar["bin"]) != built[-1]["sha256"]:
            raise SystemExit("saragossa binary modified since its build: refusing to resume")
        return
    if args.saragossa_bin:
        commit = sar["commit"]
        if sha256_file(sar["bin"]) != sar["sha256"]:
            raise SystemExit("supplied saragossa binary modified since the freeze")
    else:
        _, commit = build_saragossa(args.saragossa_src, args.build_lock, log)
    sar.update({"commit": commit, "sha256": sha256_file(sar["bin"]),
                "version": commit if args.saragossa_bin else f"origin/main {commit}",
                "built": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    write_freeze(run_dir / "freeze.json", freeze)
    journal.write({"kind": "saragossa_build", "commit": commit, "sha256": sar["sha256"],
                   "time": time.time()})


def loop(args, run_dir, freeze, journal, child, log):
    # A restart during cooldown must still pass the gate. Imported loads ran elsewhere.
    try:
        rows = journal.rows(repair_tail=True)
    except ValueError as error:
        log(f"resume refused: {error}")
        return 2
    needs_cooldown = any(r["kind"] == "entry_start" and "reused_from" not in r for r in rows)
    warned = bool(freeze.get("missing_sensors")) or any(
        r["kind"] == "cooldown" and r["reason"] == "missing_sensor" for r in rows)
    scheduled = []
    for entry in freeze["plan"]:
        rows = journal.rows()
        if entry.get("conditional"):
            decision = next((r for r in rows if r["kind"] == "repeat_decision"
                             and r["entry"] == entry["id"]), None)
            if decision is None:
                decision = repeat_decision(entry, rows, freeze["protocol"]["repeat_threshold_pct"])
                if decision is None:
                    continue
                journal.write(decision)
            if not decision["run"]:
                continue
        scheduled.append(entry)
        if entry["id"] in completed(rows):
            continue
        failed = [r for r in rows if r["kind"] == "entry_done" and r.get("model") == entry["model"]
                  and r.get("config") == entry["config"] and r["status"] == "load_failed"]
        if len(failed) >= 2:
            journal.write({"kind": "entry_done", "entry": entry["id"], "model": entry["model"],
                           "config": entry["config"], "status": "skipped_after_load_failures"})
            continue
        if freeze["configs"][entry["model"]][entry["config"]]["engine"] == "saragossa":
            ensure_saragossa(args, run_dir, freeze, journal, log)
        if needs_cooldown:
            state = cooldown(*freeze["protocol"]["cooldown"])
            timeout = state["reason"] == "timeout"
            blind = state["reason"] == "missing_sensor"
            journal.write({"kind": "cooldown", "before": entry["id"], "thermal_timeout": timeout,
                           "missing_sensor": blind, **state})
            if timeout:
                log(f"thermal_timeout before {entry['id']}, continuing after cooldown ceiling")
            elif blind and not warned:
                missing = missing_sensors(state, state.get("pressure"))
                warn_missing_sensors(log, missing, freeze["protocol"]["cooldown"])
                warned = True
        log(f"entry {entry['id']}")
        child["proc"] = subprocess.Popen(      # GPU lock already held by the campaign
            [sys.executable, "-I", "-B", str(HERE / "campaign.py"), "_entry", str(run_dir),
             entry["id"]])
        child["proc"].wait()
        child["proc"] = None
        if child.get("stop"):
            raise SystemExit(f"interrupted (signal {child['stop']}); rerunning the same command resumes")
        needs_cooldown = True
        if not any(r["kind"] == "entry_done" and r.get("entry") == entry["id"]
                   for r in journal.rows()):
            raise SystemExit(f"entry {entry['id']} has no recorded end (rc "
                             "?); rerunning resumes")

    rows = journal.rows()
    done = completed(rows)
    missing = [e["id"] for e in scheduled if e["id"] not in done]
    final_attempt = {e: r.get("attempt") for e, r in done.items()}
    measures = [r for r in rows if r["kind"] == "measure"
                and final_attempt.get(r["entry"]) == r["attempt"]]
    summary = {"entries": len(scheduled),
               "entries_reused": len(freeze.get("reuse", {}).get("entries", [])),
               "legacy_harness_accepted": freeze.get("reuse", {}).get("legacy_harness_accepted", []),
               "thermal_timeout": sum(bool(r.get("thermal_timeout")) for r in done.values()),
               "missing_sensor": sum(bool(r.get("missing_sensor")) for r in done.values()),
               "adaptive_thirds": sum(bool(e.get("conditional")) for e in scheduled),
               "entries_by_status": {s: sum(1 for r in done.values() if r["status"] == s)
                                     for s in sorted({r["status"] for r in done.values()})},
               "measures_planned": len(scheduled) * len(freeze["protocol"]["lengths"]),
               "measures_ok": sum(1 for r in measures if r["integrity"]["ok"]),
               "measures_failed": sum(1 for r in measures if not r["integrity"]["ok"]),
               "prompt_token_mismatches": sum(
                   r["integrity"]["prompt_tokens_reported"] != r["integrity"]["prompt_tokens_expected"]
                   for r in measures),
               "missing": missing,
               "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    if missing:
        log(f"incomplete, rerunning resumes: {missing}")
        return 1
    (run_dir / "DONE").write_text(summary["finished"] + "\n")
    log(f"finished: {summary}")
    return 0


def _check_qwen4(root, eng):
    from unittest.mock import patch

    w = inventory(root, root, root)[QWEN4]
    assert w["gguf"] == root / "Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_0.gguf"
    u4 = w["u4"]
    assert u4 == root / "Qwen4-35B-A3B-u4"

    def write_header(layers, bundled=False, draft=False):
        def string(value):
            return struct.pack("<Q", len(value)) + value
        data = struct.pack("<4sIQQ", b"GGUF", 3, 1, 2)
        if draft:
            data += string(b"general.architecture") + struct.pack("<I", 8) + string(b"dflash")
            data += string(b"general.name") + struct.pack("<I", 8) + string(b"Qwen4-35B-A3B-DFlash2")
        else:
            data += string(b"qwen4exp.block_count") + struct.pack("<II", 4, layers)
            data += string(b"tokenizer.chat_template") + struct.pack("<I", 8) + string(b"embedded")
        data += string(b"blk.40.nextn.eh_proj.weight" if bundled else b"output.weight")
        data += struct.pack("<IQQIQ", 2, 32, 2, 2, 32)  # two Q4_0 blocks at offset 32
        path = w["gguf_dflash" if draft else "gguf"]
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(data + bytes(-len(data) % 32 + 32 + 36))

    target = w["mlx"]
    target.mkdir()
    (target / "config.json").write_text(json.dumps({
        "model_type": "qwen4_moe", "text_config": {"num_hidden_layers": 40, "mtp_num_hidden_layers": 1,
                                                  "hidden_size": 2048, "vocab_size": 248320}}))
    index = target / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"model.embed_tokens.weight": "model.safetensors"}}))
    (target / "model.safetensors").touch()
    rows = configs(QWEN4, w, eng)
    u4_keys = {"sar-u4-ar", "sar-u4-mtp", "sar-u4-dflash"}
    assert {k for k in rows if k.startswith("sar-u4-")} == u4_keys
    assert all(rows[key]["preflight_error"] for key in u4_keys)
    for key in ("sar-mtp", "sar-dflash", "mlx-ar", "mlx-mtp", "llama-ar", "llama-mtp"):
        assert "unsupported" in rows[key], key
    assert [r["config"] for r in build_plan([QWEN4], {QWEN4: rows}, 1, LENGTHS, True)] == [
        "sar-ar", "mlx-vlm-ar"]
    assert dry_run_status({"configs": {QWEN4: rows}, "plan": [1]}) == 2

    u4.mkdir(parents=True)
    manifest = u4 / "convert_manifest.json"
    source_index = root / "Qwen4-35B-A3B-BF16/model.safetensors.index.json"
    source_index.parent.mkdir()
    source_index.write_bytes(b'{ "weight_map": {} }\n')
    conversion = {**SOURCES["qwen4_u4_conversion"],
                  "source_index_sha256": sha256_file(source_index)}
    legacy = {key: value for key, value in conversion.items() if key != "recipe"}
    manifest.write_text(json.dumps({"identity": legacy}))
    try:
        u4_identity(u4)
    except ValueError as error:
        assert conversion["recipe"] in str(error)
    else:
        raise AssertionError("accepted a conversion with quantized routing weights")
    manifest.write_text(json.dumps({"identity": conversion}))
    config = (target / "config.json").read_text()
    (u4 / "config.json").write_text(config.replace("qwen4_moe", "qwen3_5_moe"))
    (u4 / index.name).write_text(index.read_text())
    (u4 / "model.safetensors").touch()
    rows = configs(QWEN4, w, eng)
    assert all("qwen3_5_moe" in rows[key]["unsupported"] for key in u4_keys)
    assert "unsupported" not in rows["sar-ar"]
    (u4 / "config.json").write_text(config)
    rows = configs(QWEN4, w, eng)
    assert rows["sar-u4-ar"]["files"] == [u4]
    assert rows["sar-u4-mtp"]["preflight_error"] and "MTP head" in rows["sar-u4-mtp"]["unsupported"]
    assert rows["sar-u4-dflash"]["preflight_error"]
    for bad in ({"recipe": "other"}, {"keep_bf16": ["gate"]}, {"ls_revision": 2}, {"tokenizer": {}},
                {"bits_for": [["q_proj", 8]]}, {"imatrix_sha256": "a" * 64},
                {"keep_8bit": ["attention"]}, {"bits": 8}, {"source_index_sha256": ""},
                {"source_config_sha256": "b" * 64}, {"source_index_sha256": "a" * 64}):
        manifest.write_text(json.dumps({"identity": {**conversion, **bad}}))
        assert configs(QWEN4, w, eng)["sar-u4-ar"]["preflight_error"]
    manifest.write_text(json.dumps({"identity": conversion}))
    index.write_text(json.dumps({"weight_map": {"model.embed_tokens.weight": "model.safetensors",
                                                "mtp.fc_embedding.weight": "model.safetensors"}}))
    (u4 / index.name).write_text(index.read_text())
    w["dflash"].mkdir()
    draft = {"architectures": ["DFlash2DraftModel"], "hidden_size": 2048, "vocab_size": 248320,
             "dflash_config": {"target_layer_ids": [19, 23, 27, 31, 35]}, "is_causal": True}
    (w["dflash"] / "config.json").write_text(json.dumps(draft))
    (w["dflash"] / "model.safetensors").touch()
    write_header(41, bundled=True)
    rows = configs(QWEN4, w, eng)
    assert "is_causal=true" in rows["mlx-dflash"]["unsupported"]
    assert "draft-dflash" in rows["llama-dflash"]["unsupported"]
    assert rows["llama-dflash"]["preflight_error"]
    assert dry_run_status({"configs": {QWEN4: rows}, "plan": [1]}) == 2
    assert dry_run_status({"configs": {QWEN4: rows}, "plan": []}) == 2
    for key, mode in (("sar-ar", "off"), ("sar-mtp", "mtp"), ("sar-dflash", "dflash")):
        argv = rows[key]["argv"]
        assert argv[1] == "serve" and argv[argv.index("--speculation") + 1] == mode
        assert f"qwen4={target}" in argv and rows[key]["model_name"] == "qwen4"
        assert "SARAGOSSA_RUST_MTP_MAX_DRAFT" not in rows[key]["env"]
        pure = rows[key.replace("sar-", "sar-u4-")]
        assert pure["argv"] == [arg.replace(str(target), str(u4)) for arg in argv]
        assert pure["env"] == rows[key]["env"] and pure["convert_identity"] == conversion
        assert pure["files"] == [u4, *rows[key]["files"][1:]]
    assert rows["sar-dflash"]["argv"][-2:] == ["--draft-model", str(w["dflash"])]
    assert "sar-mtp3" not in rows and "sar-mtp4" not in rows
    assert "--draft-model" not in rows["mlx-vlm-ar"]["argv"]
    assert rows["mlx-mtp"]["argv"][-4:] == ["--draft-model", str(target), "--draft-kind", "mtp"]
    assert "--spec-type" not in rows["llama-ar"]["argv"]
    assert "draft-mtp" in rows["llama-mtp"]["argv"]
    assert "--spec-draft-model" not in rows["llama-mtp"]["argv"]
    assert "--spec-draft-n-max" not in rows["llama-mtp"]["argv"]
    assert "llama-mtp-n1" in OPT_IN_CONFIGS
    assert rows["llama-mtp-n1"]["argv"] == rows["llama-mtp"]["argv"] + ["--spec-draft-n-max", "1"]
    provenance = rows["llama-ar"]["gguf_provenance"]
    assert provenance["bundled_nextn"] and provenance["tensor_types"] == {"Q4_0": 1}
    assert provenance["embedded_chat_template_sha256"] == hashlib.sha256(b"embedded").hexdigest()
    assert provenance["embedded_chat_template_sha256"] != provenance["harness_chat_template_sha256"]
    write_header(5, draft=True)
    rows = configs(QWEN4, w, eng)
    assert dry_run_status({"configs": {QWEN4: rows}, "plan": [1]}) == 0
    draft["is_causal"] = False
    (w["dflash"] / "config.json").write_text(json.dumps(draft))
    rows = configs(QWEN4, w, eng)
    assert rows["mlx-dflash"]["argv"][-4:] == ["--draft-model", str(w["dflash"]), "--draft-kind", "dflash"]
    assert w["dflash"] in rows["mlx-dflash"]["files"]
    assert "draft-dflash" in rows["llama-dflash"]["argv"]
    assert str(w["gguf_dflash"]) in rows["llama-dflash"]["argv"]
    _check_reuse(root, w)
    w["gguf"].write_bytes(w["gguf"].read_bytes()[:-1])
    rows = configs(QWEN4, w, eng)
    for key in ("llama-ar", "llama-mtp", "llama-mtp-n1", "llama-dflash"):
        assert rows[key]["preflight_error"] and "truncated GGUF" in rows[key]["unsupported"]
    write_header(40)
    assert "unsupported" in configs(QWEN4, w, eng)["llama-mtp"]
    w["gguf_mtp"].touch()
    assert str(w["gguf_mtp"]) in configs(QWEN4, w, eng)["llama-mtp"]["argv"]
    write_header(48)
    assert "unsupported" in configs(QWEN4, w, eng)["llama-ar"]
    with patch("subprocess.run", side_effect=AssertionError("dry-run launched a server binary")):
        assert "not executed" in engine_version("llama", {"bin": index}, dry_run=True)


def _check_publication(root):
    from unittest.mock import patch

    view = root / "qwen4-mlx"
    view.mkdir()
    model = str(view)
    binary = root / "saragossa"
    revision = "ab" * 20
    binary.write_bytes(f"\0SARAGOSSA_GIT_SHA={revision}\n".encode())
    assert binary_commit(binary) == revision
    assert binary_commit(binary, revision[:8]) == revision
    dirty = root / "dirty"
    dirty.write_bytes(f"\0SARAGOSSA_GIT_SHA={revision}-dirty\n".encode())
    for path, expected in ((binary, "0" * 40), (view / "tokenizer.json", None),
                           (dirty, None), (dirty, revision)):
        if not path.exists():
            path.touch()
        try:
            binary_commit(path, expected)
        except ValueError:
            pass
        else:
            raise AssertionError("unverified revision accepted")
    (view / "__pycache__").mkdir()
    (view / "__pycache__/module.pyc").touch()
    (view / "other.pyc").touch()
    assert weight_files(view) == [view / "tokenizer.json"]
    missing = {"bad": {"engine": "llama", "files": [view], "argv": [str(root / "absent")]},
               "ok": {"engine": "mlx", "files": [view], "argv": [sys.executable]}}
    check_inputs(missing, view, pathlib.Path(sys.executable), False)
    assert "unsupported" not in missing["ok"] and dry_run_status({"configs": {"m": missing}, "plan": [1]}) == 2
    spec = {"model_name": model, "argv": [str(REPO / "bin/test"), str(pathlib.Path.home() / "weights"),
                                         f"--model={model}"],
            "env": {}, "files": [model]}
    freeze = {"configs": {"m": {"a": spec}}, "weights_sha256": hash_weights([view], root / ".sha-cache.json"),
              "engines": {}, "prompts": {}}
    path = root / "freeze.json"
    write_freeze(path, freeze)
    assert read_freeze(path) == freeze
    verify_freeze(root, read_freeze(path), lambda _: None)
    journal = Journal(root)
    journal.write({"kind": "load", "model_name": model})
    (root / "logs").mkdir()
    log = root / "logs/test.log"
    with patch("subprocess.Popen") as launch:
        server = Server(spec, log)
        server.log.close()
        assert launch.call_args.args[0] == spec["argv"]
    for file in (path, journal.path, log):
        data = file.read_text()
        assert "$RUN_DIR" in data and str(root) not in data and str(pathlib.Path.home()) not in data


def _check_preflight(root):
    """A runnable row must not hide a missing input on a real run."""
    from unittest.mock import patch

    model = "27b-4bit"
    target = inventory(root, root, root)[model]["mlx"]
    target.mkdir()
    (target / "tokenizer.json").touch()
    venv = root / "mlx-lm/venv/bin/python"
    venv.parent.mkdir(parents=True)
    venv.symlink_to(sys.executable)
    (root / "prompts").mkdir()
    (root / "prompts" / f"{model}.json").write_text(json.dumps({
        str(n): {"content": "x", "prompt_tokens": n, "sha256": hashlib.sha256(b"x").hexdigest()}
        for n in LENGTHS}))
    binary = root / "saragossa"
    args = argparse.Namespace(run_dir=root, engines_dir=root, models=[model], lengths=LENGTHS,
                              saragossa_bin=binary, saragossa_commit=None, dry_run=False,
                              configs=["sar-ar", "sar-dflash"], interleave=True, reps=1,
                              reuse=None, reuse_configs=None, accept_legacy_harness=False,
                              prompt_source=root, cooldown=(90, 600, 50))
    with patch(__name__ + ".model_roots", return_value=(root, root)), \
            patch(__name__ + ".machine", return_value={}), patch(__name__ + ".sh"), \
            patch(__name__ + ".engine_version", side_effect=AssertionError("probed engine")), \
            patch(__name__ + ".hash_weights", side_effect=AssertionError("hashed weights")), \
            patch("os.execve", side_effect=AssertionError("requested lock")), patch("builtins.print"):
        assert main_run(args) == 2  # missing binary
        binary.write_bytes(b"SARAGOSSA_GIT_SHA=" + b"a" * 40 + b"\n")
        assert main_run(args) == 2  # not executable
        binary.chmod(0o700)
        assert main_run(args) == 2  # sar-ar ready, sar-dflash missing
        assert not (root / "freeze.json").exists()
        args.configs, args.dry_run, args.cooldown = ["sar-ar"], True, (0, 300, 50)
        cool = {"cpu_temp_c": 40, "gpu_temp_c": 40}
        for sample, pressure, expected in (({}, 0, "macmon"), (cool, None, "thermal pressure"), (cool, 0, None)):
            with patch.object(sensors, "soc_sensors", return_value=sample), \
                    patch.object(sensors, "thermal_pressure", return_value=pressure), \
                    patch(__name__ + ".engine_version", return_value="test"), patch(__name__ + ".port_free"), \
                    patch(__name__ + ".sh", return_value="test"), patch("builtins.print") as output:
                assert main_run(args) == 0
                warnings = [call.args[0] for call in output.call_args_list if "WARNING" in call.args[0]]
                if expected:
                    assert len(warnings) == 1 and expected in warnings[0] and "45 s" in warnings[0]
                else:
                    assert not warnings


def _sample(entry, length, attempt=0):
    record = {"status": client.OK, "usage": {"prompt_tokens": length, "completion_tokens": 101},
              "events": [{"t_ns": 10, "content_chars": 0}, {"t_ns": 10**9, "reasoning_chars": 1},
                         {"t_ns": 2 * 10**9, "content_chars": 1}]}
    return {"kind": "measure", "entry": entry["id"], "attempt": attempt, "prompt_len": length,
            "model": entry["model"], "config": entry["config"], "rep": entry["rep"],
            "engine": "llama", "record": record, "integrity": integrity(record, length)}


def _check_reuse(root, weights):
    """Freeze two synthetic campaigns and intercept both before the lock."""
    from copy import deepcopy
    from unittest.mock import patch
    from qwen4_tokenizer import TEMPLATE

    old, new, legacy = root / "old", root / "new", root / "legacy"
    eng = engines(root, root / "saragossa")
    for engine in ("llama", "mlx"):
        binary = eng[engine]["bin"]
        binary.parent.mkdir(parents=True, exist_ok=True)
        binary.touch(mode=0o700)
    for name in ("tiktoken.model", "tokenizer_config.json"):
        (weights["mlx"] / name).touch()
    prompts = {str(n): {"content": "x", "prompt_tokens": n, "sha256": hashlib.sha256(b"x").hexdigest()}
               for n in (512, 4096, 16384)}
    for path in (old, new, legacy):
        (path / "prompts").mkdir(parents=True)
        for folder in ("qwen4-mlx", "qwen4-mlx-dryrun"):
            (path / folder).mkdir()
            (path / folder / "tokenizer.json").touch()
            (path / folder / "chat_template.jinja").write_text(TEMPLATE)
    source = old / "prompts" / f"{QWEN4}.json"
    target = new / "prompts" / source.name
    source.write_text(json.dumps(prompts, indent=2) + "\n")
    machine_info = dict.fromkeys(("model", "cpu", "memsize", "macos", "kernel"), "test")
    machine_info["power"] = {"mode_raw": ["powermode 0"], "low_power": False}

    def freeze_run(path, *extra):
        args = parse_args(["run", str(path), "--models", QWEN4, "--engines-dir", str(root),
                           "--saragossa-src", str(root / "src"),
                           "--gpu-lock", str(root / "lock"), "--lengths", *prompts,
                           "--configs", "llama-ar", *extra])
        try:
            return main_run(args)
        except SystemExit as error:
            assert error.code == "before lock", error.code
            return read_freeze(path / "freeze.json")

    with patch(__name__ + ".model_roots", return_value=(root, root)), \
            patch(__name__ + ".machine", return_value=machine_info), patch(__name__ + ".sh", return_value="test"), \
            patch(__name__ + ".engine_version", return_value="test"), patch(__name__ + ".port_free"), \
            patch.object(sensors, "soc_sensors", return_value={"cpu_temp_c": 40, "gpu_temp_c": 40}), \
            patch.object(sensors, "thermal_pressure", return_value=0), \
            patch.dict(SOURCES["qwen4_gguf"], lfs_sha256=sha256_file(weights["gguf"])), \
            patch("os.execve", side_effect=SystemExit("before lock")), patch("subprocess.run") as run, \
            patch("subprocess.Popen", side_effect=AssertionError("unexpected process")), \
            patch("builtins.print") as output:
        first = freeze_run(old)
        assert first["protocol"]["ctx"] == 20480
        fingerprint = first["engines"]["llama"]["harness_sha256"]
        assert fingerprint == harness_sha256("llama")
        for change in ({"extra": {"cache_prompt": True}}, {"headers": {"X-Test": "1"}}):
            with patch.dict(DIALECT["llama"], change):
                assert harness_sha256("llama") != fingerprint
        with patch(__name__ + ".request_body", return_value={"stream": False}):
            assert harness_sha256("llama") != fingerprint
        journal = Journal(old)
        for entry in first["plan"]:
            if entry.get("conditional"):
                journal.write(repeat_decision(entry, journal.rows(), 3))
                continue
            meta = {"entry": entry["id"], "attempt": 1, "model": QWEN4, "config": "llama-ar",
                    "rep": entry["rep"], "engine": "llama"}
            journal.write(_sample(entry, 512, 0))  # abandoned attempt
            journal.write({**meta, "kind": "entry_start"})
            journal.write({**meta, "kind": "load", "ready": True, "log": "logs/llama.log"})
            journal.write({**meta, "kind": "warmup", "status": client.OK})
            for length in entry["lengths"]:
                sample = _sample(entry, length, 1)
                if length != 512:  # Multiple unavailable metrics in the repeat decision.
                    sample["record"]["events"] = []
                journal.write(sample)
            journal.write({**meta, "kind": "entry_done", "status": "ok"})
        options = ("sar-u4-ar", "--reuse", str(old), "--reuse-configs", "llama-ar",
                   "--prompt-source", str(root / "absent"))
        with patch(__name__ + ".hash_weights", side_effect=AssertionError("dry-run hashed weights")):
            assert freeze_run(new, "--dry-run", "--accept-legacy-harness") == 2
            assert freeze_run(new, *options, "--dry-run", "--models", "27b-4bit") == 2
            assert "reuse refused: model 27b-4bit not in previous run" in output.call_args.args[0]
            original = source.read_bytes()
            conflict = json.dumps({**prompts, "512": {**prompts["512"], "prompt_tokens": 511}})
            source.write_text(conflict)
            assert freeze_run(new, *options, "--dry-run") == 2 and not target.exists()
            source.write_bytes(original)
            read_bytes = pathlib.Path.read_bytes
            for bad_data in (b"{", conflict.encode()):
                with patch.object(pathlib.Path, "read_bytes", autospec=True,
                                  side_effect=lambda path: bad_data if path == source else read_bytes(path)):
                    assert freeze_run(new, *options, "--dry-run") == 2
                assert not target.exists() and not target.with_suffix(".json.tmp").exists()
            assert freeze_run(new, *options, "--dry-run") == 0
            assert target.read_bytes() == original
            assert not Journal(new).path.exists()
            target.write_text(conflict)
            assert freeze_run(new, *options, "--dry-run") == 2  # conflicting local cache
        target.unlink()  # A real import also works without a preceding dry run.
        merged = freeze_run(new, *options)
        assert target.read_bytes() == original and merged["prompt_source"] == str(old / "prompts")
        assert not any("_prompts" in call.args[0] for call in run.call_args_list)
        assert freeze_run(new, *options) == merged
        assert freeze_run(new, *options, "--lengths", *reversed(prompts)) == merged
        assert freeze_run(new, *options, "--reps", "3") == 2
        assert merged["engines"]["saragossa"]["qwen4_u4_conversion"] == u4_identity(weights["u4"])
        assert str(weights["u4"] / "convert_manifest.json") in merged["weights_sha256"]
        assert len(merged["reuse"]["entries"]) == 2
        copied = Journal(new).rows()
        assert len(copied) == 15 and all(r.get("attempt", 1) == 1 for r in copied)
        assert all(r["reused_from"] == sha256_file(old / "freeze.json") for r in copied)
        assert all(r["config"] == "llama-ar" for r in copied)
        assert [r["log"] for r in copied if r["kind"] == "load"] == [str(old / "logs/llama.log")] * 2

        def finish_sar(command):
            entry = next(e for e in merged["plan"] if e["id"] == command[-1])
            assert entry["config"] == "sar-u4-ar" and entry["rep"] < 2
            for length in entry["lengths"]:
                Journal(new).write({**_sample(entry, length), "engine": "saragossa"})
            Journal(new).write({"kind": "entry_done", "entry": entry["id"], "attempt": 0, "status": "ok"})

        with patch(__name__ + ".ensure_saragossa"), \
                patch(__name__ + ".cooldown", return_value={"reason": "stable"}), \
                patch("subprocess.Popen") as launch:
            launch.return_value.wait.side_effect = lambda: finish_sar(launch.call_args.args[0])
            assert loop(None, new, merged, Journal(new), {}, lambda _: None) == 0
            assert launch.call_count == 2
        summary = json.loads((new / "summary.json").read_text())
        assert summary["entries_reused"] == 2 and summary["measures_ok"] == 12
        assert not summary["legacy_harness_accepted"]
        verify_reuse(new, merged["reuse"])
        again = reuse_snapshot(root / "again", json.loads((new / "freeze.json").read_text()), new)
        assert [r["log"] for r in map(json.loads, again.splitlines()) if r["kind"] == "load"] == [
            str(old / "logs/llama.log")] * 2
        Journal(new).path.write_text("")
        assert freeze_run(new, *options) == 2  # lost prefix, never rerun imported rows

        # Older plans scheduled the same requests in a different order.
        prior = deepcopy(first)
        prior["repo_commit"] = "a" * 40
        prior["protocol"]["lengths"].reverse()
        prior["plan"].reverse()
        for entry in prior["plan"]:
            entry["lengths"].reverse()
        write_freeze(old / "freeze.json", prior)
        reuse = ("--reuse", str(old))
        assert freeze_run(legacy, *reuse, "--dry-run") == 0
        intact = journal.path.read_bytes()
        journal.path.write_bytes(intact + b'{"kind":')
        assert freeze_run(legacy, *reuse, "--dry-run") == 2
        assert "journal.jsonl: invalid JSON on line" in output.call_args.args[0]
        assert journal.path.read_bytes() == intact + b'{"kind":'
        journal.path.write_bytes(intact)
        prior["engines"]["llama"]["harness_sha256"] = "f" * 64
        write_freeze(old / "freeze.json", prior)
        assert freeze_run(legacy, *reuse, "--accept-legacy-harness", "--dry-run") == 2
        del prior["engines"]["llama"]["harness_sha256"]
        write_freeze(old / "freeze.json", prior)
        assert freeze_run(legacy, *reuse, "--dry-run") == 2
        assert "--accept-legacy-harness" in output.call_args.args[0]
        assert freeze_run(legacy, *reuse, "--accept-legacy-harness", "--dry-run") == 0
        accepted = freeze_run(legacy, *reuse, "--accept-legacy-harness")
        decisions = accepted["reuse"]["legacy_harness_accepted"]
        assert decisions == [{"model": QWEN4, "config": "llama-ar", "engine": "llama",
                              "reused_from": sha256_file(old / "freeze.json"),
                              "old": {"repo_commit": "a" * 40, "harness_sha256": None},
                              "new": {"repo_commit": "test", "harness_sha256": fingerprint}}]
        assert Journal(legacy).rows()[0] == {"kind": "legacy_harness_accepted", **decisions[0]}
        assert loop(None, legacy, accepted, Journal(legacy), {}, lambda _: None) == 0
        summary = json.loads((legacy / "summary.json").read_text())
        assert summary["legacy_harness_accepted"] == decisions and summary["measures_ok"] == 6
        followup = json.loads((legacy / "freeze.json").read_text())
        reuse_snapshot(root / "followup", followup, legacy)
        assert followup["reuse"]["legacy_harness_accepted"] == decisions
        write_freeze(old / "freeze.json", first)

    def rejected(candidate):
        try:
            reuse_snapshot(new, candidate, old, accept_legacy_harness=True)
        except ValueError:
            return
        raise AssertionError("incompatible reuse accepted")

    for keys, value in (
            (("engines", "llama", "sha256"), "e" * 64),
            (("engines", "llama", "harness_sha256"), "f" * 64),
            (("machine", "power", "mode_raw"), ["powermode 2"]),
            (("machine", "power", "low_power"), True),
            (("weights_sha256", str(weights["gguf"]), "sha256"), "b" * 64),
            (("weights_sha256", str(new / "qwen4-mlx/chat_template.jinja"), "sha256"), "c" * 64),
            (("prompts", QWEN4, "512", "sha256"), "d" * 64),
            (("protocol", "lengths"), [512, 32768]), (("protocol", "ctx"), CTX),
            (("protocol", "reps"), 2),
            (("configs", QWEN4, "llama-ar", "env"), {"OTHER": "1"}),
            (("configs", QWEN4, "llama-ar", "argv"), ["changed"])):
        candidate = deepcopy(merged)
        part = candidate
        for key in keys[:-1]:
            part = part[key]
        part[keys[-1]] = value
        rejected(candidate)
    for lengths in ([512, 4096], [512, 4096, 4096], [512, 4096, 16384, 16384]):
        candidate = deepcopy(merged)
        candidate["plan"][0]["lengths"] = lengths
        rejected(candidate)
    candidate = deepcopy(merged)
    candidate["plan"].append(candidate["plan"][0])
    rejected(candidate)
    candidate = deepcopy(merged)
    del candidate["engines"]["llama"]["harness_sha256"]
    rejected(candidate)
    path = old / "prompts" / f"{QWEN4}.json"
    path.write_text(json.dumps({**prompts, "512": {**prompts["512"], "content": "y"}}))
    rejected(merged)
    path.write_text(json.dumps(prompts))
    rows = journal.rows()
    measures = [i for i, r in enumerate(rows) if r["kind"] == "measure" and r["attempt"] == 1]
    rows[measures[1]] = rows[measures[0]]
    journal.path.write_text("\n".join(map(json.dumps, rows)))
    rejected(merged)
    journal.path.write_text("\n".join(json.dumps(r) for r in journal.rows() if r["kind"] != "measure"))
    rejected(merged)


def _check_repetitions(root):
    from copy import deepcopy
    from unittest.mock import patch

    cfgs = {"m": {"a": {"engine": "llama"}, "b": {"engine": "llama"}}}
    plan = build_plan(["m"], cfgs, None, LENGTHS)
    third_b, third_a = plan[4:]
    assert [e["config"] for e in plan if e.get("conditional")] == ["b", "a"]
    assert not any(e.get("conditional") for e in build_plan(["m"], cfgs, 3, LENGTHS))
    staggered = build_plan(["m"], {"m": dict.fromkeys("abcd", {})}, None, LENGTHS)
    assert [e["id"] for e in staggered[4:]] == [
        "m|d|r1", "m|c|r1", "m|d|r2", "m|b|r1", "m|c|r2", "m|a|r1", "m|b|r2", "m|a|r2"]
    freeze = {"plan": plan, "configs": cfgs,
              "protocol": {"lengths": LENGTHS, "repeat_threshold_pct": 3, "cooldown": [0, 300, 50]}}
    journal = Journal(root)
    assert repeat_decision(third_a, [], 3) is None

    def finish(entry, attempt=0):
        journal.write({"kind": "entry_start", "entry": entry["id"], "attempt": attempt})
        for length in entry["lengths"]:
            row = _sample(entry, length, attempt)
            if entry["rep"] == 1 and length == 32768:
                # Only b crosses the strict threshold, only at the longest length.
                row["record"]["usage"]["completion_tokens"] = 104 if entry["config"] == "a" else 105
            journal.write(row)
        journal.write({"kind": "entry_done", "entry": entry["id"], "attempt": attempt, "status": "ok"})

    stale = _sample(plan[0], 512)
    stale["record"]["events"][1]["t_ns"] = 10
    stale["missing_sensor"] = True
    journal.write(stale)
    finish(plan[0], attempt=1)
    for entry in plan[1:4]:
        finish(entry)
    rows = journal.rows()
    assert not repeat_decision(third_a, rows, 3)["run"]
    for key in (plan[0]["id"], plan[3]["id"]):
        for flag in ("thermal_timeout", "missing_sensor"):
            flagged = deepcopy(rows)
            completed(flagged)[key][flag] = True
            decision = repeat_decision(third_a, flagged, 3)
            assert decision["run"] and decision["triggers"] == [{"entry": key, "reason": flag}]
    assert repeat_decision(third_b, rows, 3)["triggers"] == [
        {"length": 32768, "metric": "decode_tok_s", "values": [100.0, 104.0]}]
    for i, status in ((0, "load_failed"), (3, "crash"), (3, "watchdog"), (0, "interrupted")):
        failed = deepcopy(rows)
        key = plan[i]["id"]
        next(r for r in failed if r["entry"] == key and r["kind"] == "entry_done")["status"] = status
        decision = repeat_decision(third_a, failed, 3)
        if status in RETRY:
            assert decision is None
        else:
            assert decision["run"] and all(t["missing_entry"] == key for t in decision["triggers"])
    samples = [r for r in rows if r["kind"] == "measure" and r["config"] == "a"
               and r["prompt_len"] == 4096]
    samples[1]["record"]["usage"]["completion_tokens"] = 1
    assert repeat_decision(third_a, rows, 3)["triggers"] == [
        {"length": 4096, "metric": "decode_tok_s", "reason": "incomplete pair"}]
    samples[1]["record"]["usage"]["completion_tokens"] = 101
    for row, rate in zip(samples, (100, 104)):
        row["record"]["timings"] = {"prompt_per_second": rate}
    assert repeat_decision(third_a, rows, 3)["triggers"][0]["metric"] == "engine_prefill_tok_s"
    samples[1]["record"]["events"][1]["t_ns"] = 900_000_000
    assert "ttft_s" in {t["metric"] for t in repeat_decision(third_a, rows, 3)["triggers"]}
    samples[1]["integrity"]["ok"] = False
    decision = repeat_decision(third_a, rows, 3)
    assert decision["run"] and decision["unavailable"]
    assert decision["triggers"] == [{"length": 4096, "missing_entry": plan[3]["id"]}]
    journal.path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with patch("subprocess.Popen") as launch, patch(__name__ + ".cooldown") as wait:
        launch.return_value.wait.side_effect = lambda: finish(
            next(e for e in plan if e["id"] == launch.call_args.args[0][-1]))
        wait.return_value = {"reason": "stable"}
        for _ in range(2):
            assert loop(None, root, freeze, journal, {}, lambda _: None) == 0
        assert [call.args[0][-1] for call in launch.call_args_list] == [third_b["id"], third_a["id"]]
    assert len([r for r in journal.rows() if r["kind"] == "repeat_decision"]) == 2
    summary = json.loads((root / "summary.json").read_text())
    assert summary["entries"] == 6 and summary["adaptive_thirds"] == 2
    assert summary["measures_planned"] == summary["measures_ok"] + 1 == 6 * len(LENGTHS)


def _check_cooldown_loop(root):
    from unittest.mock import patch

    cfgs = {"m": {"a": {"engine": "llama"}}}
    lengths = [512, 4096]
    plan = build_plan(["m"], cfgs, 4, lengths)
    freeze = {"plan": plan, "configs": cfgs, "protocol": {"lengths": lengths, "cooldown": [0, 300, 50]}}
    journal, messages = Journal(root), []

    def finish():
        entry = next(e for e in plan if e["id"] == launch.call_args.args[0][-1])
        meta = entry_metadata(entry, "llama", journal.rows())
        journal.write({"kind": "entry_start", **meta})
        for length in entry["lengths"]:
            journal.write({**_sample(entry, length), **meta})
        journal.write({"kind": "entry_done", **meta, "status": "ok"})

    missing = {"reason": "missing_sensor", "pressure": 0}
    with patch("subprocess.Popen") as launch, \
            patch(__name__ + ".cooldown", side_effect=[{"reason": "timeout"}, missing, missing]):
        launch.return_value.wait.side_effect = finish
        for _ in range(2):  # Resume neither relaunches nor double-counts entries.
            assert loop(None, root, freeze, journal, {}, messages.append) == 0
        assert launch.call_count == 4 and (root / "DONE").exists()
    assert sum("WARNING" in message for message in messages) == 1
    rows = journal.rows()
    for flag, affected in (("thermal_timeout", plan[1:2]), ("missing_sensor", plan[2:])):
        tagged = [(r["kind"], r.get("entry", r.get("before"))) for r in rows if r.get(flag)]
        assert tagged == [(kind, e["id"]) for e in affected
                          for kind in ("cooldown", "entry_start", "measure", "measure", "entry_done")]
        stable = {"kind": "cooldown", "before": affected[0]["id"], "reason": "stable"}
        retry = entry_metadata(affected[0], "llama", [*rows, stable])
        assert retry["attempt"] == 1 and not retry.get(flag)
    summary = json.loads((root / "summary.json").read_text())
    assert summary["thermal_timeout"] == 1 and summary["missing_sensor"] == 2
    assert summary["entries_by_status"] == {"ok": 4} and summary["measures_ok"] == 8


def _check_cooldown():
    from unittest.mock import patch

    cool = {"gpu_temp_c": 50, "cpu_temp_c": 49}
    hot = dict(cool, cpu_temp_c=51)
    # Even a complete cool pair cannot shorten the floor if a sleep returns early.
    with patch.object(sensors, "soc_sensors", return_value=cool), \
            patch.object(sensors, "thermal_pressure", return_value=0), \
            patch("time.monotonic", side_effect=[0, 40, 44, 45]), patch("time.sleep") as sleep:
        result = cooldown(45, 45)
        assert result["reason"] == "stable" and result["waited_s"] == 45
        assert [call.args[0] for call in sleep.call_args_list] == [40, 5, 1]
    for floor, ceiling, sample, reason, expected in (
            (90, 300, cool, "stable", [85, 5]),
            (45, 45, cool, "stable", [40, 5]),
            (12, 12, hot, "timeout", [7, 5]),
            (60, 300, {}, "missing_sensor", [55, 5]),
            (3, 300, {}, "missing_sensor", [5] * 9),
            (3, 7, {}, "missing_sensor", [5, 2]),
            (0, 7, {}, "missing_sensor", [5, 2])):
        sleeps = []
        with patch.object(sensors, "soc_sensors", return_value=sample), \
                patch.object(sensors, "thermal_pressure", return_value=0), \
                patch("time.monotonic", side_effect=lambda: sum(sleeps)), \
                patch("time.sleep", side_effect=sleeps.append):
            result = cooldown(floor, ceiling)
            assert result["reason"] == reason and sleeps == expected
            assert floor <= result["waited_s"] == sum(sleeps) <= ceiling
    for samples, pressures, wait, reason in (
            ([cool] * 2, [0, 0], 0, "stable"),
            ([cool] * 2, [0, 0], 5, "stable"),
            ([cool, hot, cool, cool], [0] * 4, 15, "stable"),
            ([cool] * 4, [0, 1, 0, 0], 15, "stable"),
            ([cool] * 4, [0, None, 0, 0], 15, "stable"),
            ([cool, {}, cool, cool], [0] * 4, 15, "stable"),
            ([dict(cool, gpu_temp_c=51)] * 3, [0] * 3, 7, "timeout"),
            ([hot] * 9 + [{}, hot], [0] * 11, 50, "timeout"),
            ([hot] + [{}] * 10, [0] * 11, 50, "timeout"),
            ([cool] * 12, [1] * 9 + [None, 0, 0], 55, "stable"),
            ([{}] * 10, [0] * 10, 45, "missing_sensor"),
            ([cool] * 10, [None] * 10, 45, "missing_sensor"),
            ([cool] * 11, [1] * 11, 50, "timeout")):
        sleeps = []
        with patch.object(sensors, "soc_sensors", side_effect=samples), \
                patch.object(sensors, "thermal_pressure", side_effect=pressures), \
                patch("time.monotonic", side_effect=lambda: sum(sleeps)), \
                patch("time.sleep", side_effect=sleeps.append):
            result = cooldown(max_s=wait if reason == "timeout" or wait == 0 else 300)
            assert result["waited_s"] == wait and result["reason"] == reason
            assert result["pressure"] == pressures[-1]


def _self_check():
    cfgs = {"m": {"a": {}, "b": {}, "c": {"unsupported": "x"}}}
    plan = build_plan(["m"], cfgs, 3, LENGTHS)
    assert [e["config"] for e in plan] == ["a", "b", "b", "a", "a", "b"]
    cfgs = {"m": {"s": {"engine": "saragossa"}, "a": {}, "b": {"engine": "saragossa"}}}
    assert [e["config"] for e in build_plan(["m"], cfgs, 2, LENGTHS)] == ["a", "a", "s", "b", "b", "s"]
    assert [e["config"] for e in build_plan(["m"], cfgs, 2, LENGTHS, True)] == \
        ["s", "a", "b", "b", "a", "s"]
    cfgs = {"m": {"s": {"engine": "saragossa"}, "l": {"engine": "llama"}},
            "n": {"s": {"engine": "saragossa"}, "l": {"engine": "llama"}}}
    order = [(e["model"], e["config"]) for e in build_plan(["m", "n"], cfgs, 1, LENGTHS)]
    assert order == [("m", "l"), ("n", "l"), ("m", "s"), ("n", "s")]
    assert plan[1]["lengths"] == [512, 4096, 16384, 32768]
    assert plan[2]["lengths"] == list(reversed(LENGTHS))
    for lengths in (LENGTHS, EXTENDED_LENGTHS, (512,), (1, 2), (1, 2, 3), (1, 2, 3, 4, 5)):
        orders = [length_order(lengths, rep) for rep in range(len(lengths))]
        assert all(set(column) == set(lengths) for column in zip(*orders))
        assert length_order(lengths, len(lengths)) == orders[0]
        if len(lengths) % 2 == 0:
            assert all(a == b[::-1] for a, b in zip(orders[::2], orders[1::2]))
    assert EXTENDED_LENGTHS == (512, 1024, 4096, 8192, 16384, 32768)
    assert CTX > max(EXTENDED_LENGTHS) + MAX_TOKENS
    defaults = parse_args(["run", "out"])
    assert defaults.lengths == LENGTHS and defaults.reps is None and defaults.cooldown == [0, 300, 50]
    extended = parse_args(["run", "out", "--extended-lengths", "--reps", "4"])
    assert extended.lengths == EXTENDED_LENGTHS and extended.reps == 4
    assert len(nonce("x")) == 16 and nonce("x") == nonce("x") != nonce("y")
    prompt = {"content": NONCE_LINE.format(nonce="0" * 16) + "body"}
    assert content_with_nonce(prompt, "1" * 16) == "Request id: 1111111111111111\n\nbody"
    good = {"status": client.OK, "usage": {"completion_tokens": 5, "prompt_tokens": 9},
            "content": "x"}
    assert integrity(good, 9)["ok"]
    assert not integrity(good, 10)["ok"]
    assert not integrity({**good, "usage": {"completion_tokens": 5}}, 9)["ok"]
    assert not integrity({**good, "status": client.TIMEOUT}, 9)["ok"]
    assert not integrity({"status": client.OK, "usage": {"completion_tokens": 0}}, 9)["ok"]
    import tempfile  # noqa: PLC0415
    import warnings
    _check_cooldown()
    with tempfile.TemporaryDirectory() as tmp:
        _check_cooldown_loop(pathlib.Path(tmp))
    with tempfile.TemporaryDirectory() as tmp:
        _check_repetitions(pathlib.Path(tmp))
    with tempfile.TemporaryDirectory() as tmp:
        _check_preflight(pathlib.Path(tmp))
    with tempfile.TemporaryDirectory() as tmp:
        _check_publication(pathlib.Path(tmp))
    with tempfile.TemporaryDirectory() as tmp:
        journal = Journal(tmp)
        journal.write({"kind": "a"})
        fragment = b'{"kind": "trunc'
        with open(journal.path, "ab") as handle:
            handle.write(fragment)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            journal.write({"kind": "b"})
        assert "journal.jsonl" in str(caught[0].message) and "line 2" in str(caught[0].message)
        assert [p.read_bytes() for p in pathlib.Path(tmp).glob("journal.jsonl.partial-*")] == [fragment]
        assert [r["kind"] for r in journal.rows()] == ["a", "b"]
        journal.write({"kind": "measure", "entry": "e", "attempt": 0, "integrity": integrity(good, 10)})
        journal.write({"kind": "entry_done", "entry": "e", "attempt": 0, "status": "ok"})
        freeze = {"plan": [{"id": "e"}], "protocol": {"lengths": [10]}}
        assert loop(None, pathlib.Path(tmp), freeze, journal, {}, lambda _: None) == 0
        summary = json.loads((pathlib.Path(tmp) / "summary.json").read_text())
        assert summary["measures_failed"] == summary["prompt_token_mismatches"] == 1
        corrupt = journal.path.read_bytes().replace(b"\n", b"\n" + fragment + b"\n", 1)
        journal.path.write_bytes(corrupt)
        messages = []
        assert loop(None, pathlib.Path(tmp), freeze, journal, {}, messages.append) == 2
        assert "journal.jsonl: invalid JSON on line 2" in messages[0]
        assert journal.path.read_bytes() == corrupt
    ext, root = pathlib.Path("/e"), pathlib.Path("/m")
    inv = inventory(ext, root, root)
    eng = engines(ext, pathlib.Path("/bin/saragossa"))
    assert eng["llama"]["bin"] == ext / "llama.cpp/b13590/llama-b13590/llama-server"
    with tempfile.TemporaryDirectory() as tmp:
        _check_qwen4(pathlib.Path(tmp).resolve(), eng)
    c35 = configs("35b-a3b-4bit", inv["35b-a3b-4bit"], eng)
    assert "unsupported" in c35["llama-ar"] and "unsupported" in c35["llmd-ar"]
    assert c35["sar-mtp"]["env"]["SARAGOSSA_RUST_MTP_SIDECAR"].endswith("mtp.safetensors")
    c4 = configs("27b-4bit", inv["27b-4bit"], eng)
    short = configs("27b-4bit", inv["27b-4bit"], eng, ctx=20480)
    assert c4["ollama-ar"]["model_name"] != short["ollama-ar"]["model_name"]
    assert str(CTX) in c4["llama-ar"]["argv"] and "20480" in short["llama-ar"]["argv"]
    assert "--quant" in c4["mistralrs-ar"]["argv"]
    assert "--quant" not in configs("27b-bf16", inv["27b-bf16"], eng)["mistralrs-ar"]["argv"]
    assert c4["sar-ar"]["env"]["SARAGOSSA_RUST_MTP_DECODE"] == "0"
    assert c4["sar-mtp4"]["env"]["SARAGOSSA_RUST_MTP_MAX_DRAFT"] == "4"
    assert SPECIAL.sub("", "a<|im_end|>b<|image_pad|>c || x|y") == "abc || x|y"
    sha = SOURCES["qwen4_dflash_conversion"]["output_sha256"]
    assert converted_draft({"/d": {"sha256": sha}}, pathlib.Path("/d"))
    assert not converted_draft({"/d": {"sha256": "0" * 64}}, pathlib.Path("/d"))
    assert not converted_draft({}, pathlib.Path("/d"))


def parse_args(argv):
    scratch = os.environ.get("BENCH_SCRATCH", str(pathlib.Path.home() / ".cache/saragossa"))
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["run"])
    parser.add_argument("run_dir")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--reuse", metavar="RUN_DIR", help="import matching competitor results into a fresh run")
    parser.add_argument("--reuse-configs", nargs="+", help="restrict --reuse to these competitor configurations")
    parser.add_argument("--accept-legacy-harness", action="store_true",
                        help="allow --reuse from a freeze without a request harness hash and record the exception")
    parser.add_argument("--reps", type=int,
                        help="fixed repetitions (default: two, third for a cooldown timeout, missing sensors, "
                             "incomplete pairs or spread over 3%%)")
    lengths = parser.add_mutually_exclusive_group()
    lengths.add_argument("--lengths", type=int, nargs="+", default=LENGTHS)
    lengths.add_argument("--extended-lengths", dest="lengths", action="store_const", const=EXTENDED_LENGTHS,
                         help="also measure 1024 and 8192 tokens")
    parser.add_argument("--models", nargs="+", choices=["27b-4bit", QWEN4, "35b-a3b-4bit", "27b-bf16"])
    parser.add_argument("--configs", nargs="+", help="subset of configurations")
    parser.add_argument("--engines-dir", default=os.environ.get("EXT_ENGINES", REPO / "ext-engines"))
    parser.add_argument("--saragossa-src", default=os.environ.get("SARAGOSSA_SRC", f"{scratch}/campaign-src"),
                        help="detached worktree on origin/main, built at launch")
    parser.add_argument("--saragossa-bin", help="existing executable with an embedded clean Git SHA (no build)")
    parser.add_argument("--saragossa-commit", help="verify this Git SHA against --saragossa-bin")
    parser.add_argument("--interleave", action="store_true",
                        help="saragossa in the competitors' round-robin (requires --saragossa-bin)")
    parser.add_argument("--cooldown", type=int, nargs=3, metavar=("MIN_S", "MAX_S", "TARGET_C"),
                        default=[0, COOLDOWN_MAX_S, COOLDOWN_C],
                        help="cooldown between entries: floor, ceiling, CPU and GPU target")
    parser.add_argument("--prompt-source", default=str(REPO / "src"),
                        help="Rust sources for RUN_DIR/prompts (ignored with --reuse)")
    parser.add_argument("--gpu-lock", default=os.environ.get("GPU_LOCK", f"{scratch}/gpu.lock"))
    parser.add_argument("--prio", type=int, default=2, help="gpulock priority (0 = highest)")
    parser.add_argument("--busy-flag", default=f"{scratch}/bench-en-cours",
                        help="present during the campaign: other agents do not build")
    parser.add_argument("--build-lock", default=os.environ.get("BUILD_LOCK", f"{scratch}/build.lock"))
    return parser.parse_args(argv)


if __name__ == "__main__":
    if sys.argv[1:] in ([], ["--self-test"]):
        _self_check()
        print("campaign: self-test ok")
        sys.exit(0)
    if sys.argv[1] == "_entry":
        sys.exit(run_entry(pathlib.Path(sys.argv[2]), sys.argv[3]))
    if sys.argv[1] == "_prompts":
        build_prompts(sys.argv[2], sys.argv[3], sys.argv[4], [int(x) for x in sys.argv[5:]])
        sys.exit(0)
    if sys.argv[1] == "_qwen4_view":
        from qwen4_tokenizer import prepare
        prepare(pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]))
        sys.exit(0)
    sys.exit(main_run(parse_args(sys.argv[1:])))
