"""Convert the official DeepFilterNet3 checkpoint (`model_120.ckpt.best`) to safetensors.

Usage: python3 -I -B tools/voice/convert_dfn3.py <DeepFilterNet3>/checkpoints/model_120.ckpt.best dfn3.safetensors

The checkpoint is a PyTorch pickle: it is read with `weights_only=True`, without
executing arbitrary code. Only floating-point tensors are kept
(`num_batches_tracked` is an integer and useless at inference).
"""
import sys

import torch
from safetensors.torch import save_file

src, dst = sys.argv[1:3]
state = torch.load(src, weights_only=True, map_location="cpu")
tensors = {k: v.float().contiguous() for k, v in state.items() if v.dtype.is_floating_point}
save_file(tensors, dst, metadata={"source": "Rikorose/DeepFilterNet DeepFilterNet3", "license": "MIT OR Apache-2.0"})
print(f"{len(tensors)} tensors, {sum(v.numel() for v in tensors.values())} parameters -> {dst}")
