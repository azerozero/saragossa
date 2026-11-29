"""Fixture N1 : petit modèle Olala aléatoire et sorties de `modeling_olala.py`.

Le code de modélisation d'OVH (révision figée dans RECIPE.json) n'est pas
vendu ici : `<src>` contient `modeling_olala.py` et `configuration_olala.py`
copiés de la révision HF. Les poids suivent les dtypes du checkpoint publié
(BF16, sauf les scalaires et biais F32) ; le forward d'oracle tourne en f32,
attention eager, chemins PyTorch purs de Mamba-3 et du MoE.

Usage : python -I tools/olala/make_mini_fixture.py <src> tests/fixtures/olala_mini
"""

import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

os.environ["OLALA_TORCH_MAMBA3"] = "1"
os.environ["OLALA_TORCH_MOE"] = "1"
os.environ["OLALA_ATTN_IMPL"] = "eager"
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402
from safetensors.numpy import save_file as save_np  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
from transformers import AutoConfig, AutoModelForCausalLM  # noqa: E402

torch.set_grad_enabled(False)
torch.set_num_threads(1)
SEED = 20261128
TOKENS = 20
GREEDY = 8
REVISION = "94836be2ae9bfd5c7c7e7f68f481c9f14f2ee6ea"

# Dimensions réduites ; slw_wsize=8 < TOKENS exerce la fenêtre glissante.
MINI = dict(
    hidden_size=64, mamba_headdim=16, mamba_d_state=16, mamba_mimo_dim=4,
    num_attention_heads=8, num_signal_heads_diff=6, head_dim=16, tpa_rank=4,
    layers_config="MMVMV", num_hidden_layers=5, moe_num_routed_experts=8,
    num_experts=8, moe_num_active_experts=2, num_experts_per_tok=2,
    moe_routed_input_dim=16, moe_routed_intermediate_size=32,
    moe_shared_intermediate_size=32, vocab_size=256, slw_wsize=8,
    bos_token_id=0, eos_token_id=1, pad_token_id=0,
)
F32_SUFFIXES = ("geodesic_mixer.scale", "geodesic_mixer.bias", "geodesic_mixer.prosres_scalar",
                "geodesic_mlp.scale", "geodesic_mlp.bias", "geodesic_mlp.prosres_scalar",
                "B_bias", "C_bias", "mixer.D", "dt_bias", "in_proj_mimo_x", "in_proj_mimo_z",
                "out_proj_mimo", "moe_gate.weight", "expert_bias", "softmax_scaler")


def randomize(name, t, g):
    n = lambda std, mean=0.0: torch.randn(t.shape, generator=g) * std + mean  # noqa: E731
    if name.endswith("prosres_scalar"):
        return torch.ones_like(t)
    if name.endswith(".scale"):
        return n(0.2, 1.0)
    if name.endswith(".bias") and "geodesic" in name:
        return n(0.05)
    if name.endswith(("B_bias", "C_bias", "mixer.D", "softmax_scaler")):
        return n(0.2, 1.0)
    if name.endswith("dt_bias"):
        return n(0.5, -3.0)
    if "mimo" in name:
        return n(0.1, 0.25)
    if name.endswith("norm.weight"):
        return n(0.1)
    if name.endswith("expert_bias"):
        return n(0.02)
    if t.dim() >= 2:
        return n(1.0 / t.shape[-1] ** 0.5)
    raise SystemExit(f"paramètre non prévu : {name}")


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    real = json.loads((src / "config.json").read_text())
    cfg_json = {**real, **MINI}
    with tempfile.TemporaryDirectory() as tmp:
        for f in ("modeling_olala.py", "configuration_olala.py"):
            shutil.copy(src / f, tmp)
        Path(tmp, "config.json").write_text(json.dumps(cfg_json))
        config = AutoConfig.from_pretrained(tmp, trust_remote_code=True)
        model = AutoModelForCausalLM.from_config(config, trust_remote_code=True, dtype=torch.float32).eval()
    g = torch.Generator().manual_seed(SEED)
    stored = {}
    for name, t in model.state_dict().items():
        value = randomize(name, t, g)
        if not name.endswith(F32_SUFFIXES):
            value = value.to(torch.bfloat16)
        stored[name] = value.contiguous()
        t.copy_(value.float())
    save_file(stored, str(out / "model.safetensors"))
    (out / "config.json").write_text(json.dumps(cfg_json, indent=1, sort_keys=True) + "\n")

    ids = torch.randint(2, MINI["vocab_size"], (1, TOKENS), generator=g)
    o = model(input_ids=ids, use_cache=False, output_hidden_states=True)
    seq, greedy = ids[0].tolist(), []
    for _ in range(GREEDY):
        nxt = int(model(input_ids=torch.tensor([seq]), use_cache=False, logits_to_keep=1).logits[0, -1].argmax())
        greedy.append(nxt)
        seq.append(nxt)
    save_np({
        "ids": ids[0].numpy().astype(np.int64),
        "hidden": torch.stack([h[0] for h in o.hidden_states]).float().numpy(),
        "logits": o.logits[0].float().numpy(),
        "greedy_ids": np.array(greedy, dtype=np.int64),
    }, str(out / "golden.safetensors"))
    recipe = {
        "script": "tools/olala/make_mini_fixture.py", "seed": SEED, "tokens": TOKENS, "greedy": GREEDY,
        "revision": REVISION,
        "modeling_sha256": hashlib.sha256((src / "modeling_olala.py").read_bytes()).hexdigest(),
        "torch": torch.__version__, "transformers": transformers.__version__,
        "env": {k: os.environ[k] for k in ("OLALA_TORCH_MAMBA3", "OLALA_TORCH_MOE", "OLALA_ATTN_IMPL")},
        "dtype": "float32",
    }
    (out / "RECIPE.json").write_text(json.dumps(recipe, indent=1) + "\n")
    print("greedy", greedy)


if __name__ == "__main__":
    main()
