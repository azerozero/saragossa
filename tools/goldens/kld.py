"""KL on a corpus, in the style of llama-perplexity --kl-divergence.

mlx-lm float32 reference on kld/corpus.txt (public domain: Project
Gutenberg no. 1661, excerpt from "A Scandal in Bohemia"). 8 chunks of 512
tokens; the last 256 positions of each chunk are scored. Each
position keeps the float32 top-64 and the remaining mass. The same script then measures
mlx-lm bf16 against this reference: that is the reference's own noise,
the denominator of the ratio checked in Rust.

Gemma 4 instruct does not predict raw text (README, "Gemma 4 on raw
text"): its chunks are the 8 prompts of tools/quant/chat_kl.py followed by the
greedy answer of the float32 reference, of which the last 128 tokens are scored.

Run under the GPU lock, SARAGOSSA_GOLDEN_CAPTURE=1, without downloading.
"""
import argparse
import gc
import math
import struct
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import LOGITS_PACKAGES, OUT, local_model, provenance, require_versions, write, write_json

CHUNKS, CTX, SCORED, K = 8, 512, 256, 64
CHAT_MODELS, CHAT_TOKENS, CHAT_SCORED = ("gemma4",), 192, 128


def chunk_ids(tokenizer):
    ids = tokenizer.encode((OUT / "kld/corpus.txt").read_text(), add_special_tokens=False)
    bos = [] if tokenizer.bos_token_id is None else [tokenizer.bos_token_id]
    width = CTX - len(bos)
    if len(ids) < CHUNKS * width:
        raise RuntimeError(f"corpus too short: {len(ids)} tokens")
    return [bos + ids[i * width:(i + 1) * width] for i in range(CHUNKS)]


def chat_ids(mx, model, tokenizer):
    from mlx_lm.generate import generate_step
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "quant"))
    from chat_kl import PROMPTS
    chunks = []
    for prompt in PROMPTS:
        ids = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True)
        answer = []
        for token, _ in generate_step(mx.array(ids), model, max_tokens=CHAT_TOKENS):
            if int(token) in tokenizer.eos_token_ids:
                break
            answer.append(int(token))
        if len(answer) <= CHAT_SCORED:
            raise RuntimeError(f"answer too short ({len(answer)} tokens): {prompt}")
        chunks.append(ids + answer)
    return chunks


def canonical_embed_scale(mx, model):
    """√hidden rounded to bf16, as in transformers (scale.to(weight.dtype)) and
    mlx-lm Gemma 3; mlx-lm Gemma 4 keeps a Python float, exact only in f32."""
    for module in model.modules():
        if isinstance(getattr(module, "embed_scale", None), float):
            module.embed_scale = mx.array(module.embed_scale, mx.bfloat16).item()


def logprobs(mx, model, chunk, scored):
    # Position t predicts token t + 1: we score the last `scored` tokens.
    logits = model(mx.array([chunk]))[0, len(chunk) - scored - 1:len(chunk) - 1].astype(mx.float32)
    return logits - mx.logsumexp(logits, axis=-1, keepdims=True)


def stats(kls, deltas, same):
    deltas = sorted(deltas)
    return dict(positions=len(kls), mean_kl=sum(kls) / len(kls),
                p99_delta_p=deltas[int(0.99 * (len(deltas) - 1))], max_delta_p=deltas[-1],
                same_top=sum(same) / len(same))


def main():
    require_versions(LOGITS_PACKAGES)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["qwen38", "qwen36_moe", "gemma3", "gemma4", "llama32_1b", "mistral7b"], required=True)
    args = parser.parse_args()
    path = local_model(args.model)
    import mlx.core as mx
    from mlx_lm import load
    mx.set_default_device(mx.gpu)

    model, tokenizer = load(path)
    model.set_dtype(mx.float32)
    canonical_embed_scale(mx, model)
    mx.eval(model.parameters())
    chat = args.model in CHAT_MODELS
    chunks = chat_ids(mx, model, tokenizer) if chat else chunk_ids(tokenizer)
    scored = CHAT_SCORED if chat else SCORED
    reference = []  # per position: (top-K ids, top-K logprobs)
    nll = []
    for chunk in chunks:
        lp = logprobs(mx, model, chunk, scored)
        targets = mx.array(chunk[len(chunk) - scored:])
        nll += (-mx.take_along_axis(lp, targets[:, None], axis=-1)[:, 0]).tolist()
        top = mx.argsort(-lp, axis=-1)[:, :K]
        values = mx.take_along_axis(lp, top, axis=-1)
        mx.eval(top, values)
        reference += zip(top.tolist(), values.tolist())
    del model
    gc.collect()
    mx.clear_cache()

    model, _ = load(path)  # native dtype of the checkpoint, bf16 for these models
    kls, deltas, same = [], [], []
    for index, chunk in enumerate(chunks):
        lp = logprobs(mx, model, chunk, scored)
        argmax = mx.argmax(lp, axis=-1)
        mx.eval(lp, argmax)
        for row in range(scored):
            ids, ref = reference[index * scored + row]
            p = [math.exp(v) for v in ref]
            q = [math.exp(v) for v in lp[row][mx.array(ids)].tolist()]
            pairs = list(zip(p, q)) + [(max(1 - sum(p), 0.0), max(1 - sum(q), 0.0))]
            kls.append(sum(a * math.log(a / max(b, 1e-300)) for a, b in pairs if a > 0))
            deltas.append(max(abs(a - b) for a, b in pairs))
            same.append(int(argmax[row].item()) == ids[0])
    noise = stats(kls, deltas, same)
    print(args.model, "mlx bf16 / f32 :", noise)
    # f32 perplexity of the scored tokens: an instruct model that does not predict raw
    # text (Gemma 4) shows up here before any comparison.
    print(args.model, "f32 perplexity:", math.exp(sum(nll) / len(nll)))

    source = provenance(args.model, path, LOGITS_PACKAGES)
    source["float32_control"] = True
    flat = [x for ids, values in reference for x in (*map(float, ids), *values)]
    write("kld", args.model, struct.pack(f"<{len(flat)}f", *flat), "f32",
          [len(chunks) * scored, 2, K], source, "ratio au bruit mlx bf16 / f32, voir README",
          layout="par position : K ids (entiers exacts en f32) puis K logprobs float32")
    write_json("kld", f"{args.model}_meta", dict(model=args.model, chunks=chunks, scored=scored,
               top_k=K, mlx_bf16_noise=noise), source, "ratio au bruit mlx bf16 / f32, voir README")


if __name__ == "__main__":
    main()
