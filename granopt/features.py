"""Frozen MiniLM features. Nothing in this module learns corpus statistics."""

import os
from functools import lru_cache

import numpy as np

from .assets import encoder_assets
from .common import DATA, ENCODER, LOCAL, digest, read_json, settings, write_json


@lru_cache(maxsize=1)
def load_encoder(threads):
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(threads)
    folder = LOCAL / "minilm"
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModel.from_pretrained(folder, local_files_only=True, use_safetensors=True)
    return tokenizer, model.eval()


def encode_prompts(prompts, config):
    tokenizer, model = load_encoder(config["encoder_threads"])
    import torch

    out = np.empty((len(prompts), 385), dtype=np.float32)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    batch_size = config["encode_batch"]
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            texts = [prompts[i] for i in idx]
            tokens = tokenizer(
                texts, padding=True, truncation=True, max_length=256, return_tensors="pt"
            )
            states = model(**tokens).last_hidden_state
            mask = tokens.attention_mask.unsqueeze(-1)
            pooled = (states * mask).sum(1) / mask.sum(1).clamp(min=1)
            out[idx, :384] = torch.nn.functional.normalize(pooled, dim=1).numpy()
            out[idx, 384] = np.log1p([len(t) for t in texts])
            if len(order) > 500 and start % (batch_size * 25) == 0:
                print(f"Encoding {start + len(idx)}/{len(order)}", flush=True)
    if not np.isfinite(out).all():
        raise ValueError("Bad encoder output")
    return out


def fingerprint():
    return {
        "prompts": digest(DATA / "prompts.json"),
        "revision": ENCODER,
        "pooling": "mean-mask-256-length-v1",
        "batch": settings()["encode_batch"],
    }


def encode():
    encoder_assets()
    meta, target = DATA / "features.json", DATA / "features.npy"
    spec = fingerprint()
    if meta.exists() and target.exists() and read_json(meta) == {**spec, "hash": digest(target)}:
        print("Reusing verified MiniLM features")
        return
    prompts = read_json(DATA / "prompts.json")
    # A single long prompt can make a fixed-width Unicode array exceed 40 GiB.
    unique = sorted(set(prompts))
    lookup = {text: i for i, text in enumerate(unique)}
    inverse = np.fromiter((lookup[text] for text in prompts), dtype=np.intp)
    x = encode_prompts(unique, settings())[inverse]
    np.save(target, x)
    write_json(meta, {**spec, "hash": digest(target)})


def features():
    target = DATA / "features.npy"
    if read_json(DATA / "features.json") != {**fingerprint(), "hash": digest(target)}:
        raise ValueError("Stale features. Rerun encode.")
    return np.load(target, mmap_mode="r")


if __name__ == "__main__":
    encode()
