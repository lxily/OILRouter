"""One-way adapter. This is the only V26 stage that opens benchmark records."""
from collections import Counter
from hashlib import sha256
import re

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize

from granopt.assets import benchmark_assets, encoder_assets
from granopt.common import DATA, ENCODER, LOCAL, SEEDS, digest, read_json, write_json
from granopt.data import compact_records, index_records, official, training_arrays
from granopt.features import encode_prompts
from granopt_v5.context import text_features

CACHE = LOCAL / "v26"
ENCODING = {"encode_batch": 64, "encoder_threads": 6}
SIZE = 3738


def lexical(texts):
    """Capture recurring terms and paths inside long requests without a vocabulary fit."""
    words, style = text_features(texts)

    def documents():
        for text in texts:
            if len(text) > 16384:
                # Equal coverage of opening, interior and closing passages.
                text = "\n".join(text[i:i+1024] for i in np.linspace(0, len(text)-1024, 16, dtype=int))
            paths = re.findall(r"(?iu)\b([^\W\d_]{3,})[./\\][\w]", text)
            yield text + " " + " ".join("path" + w for w in paths)

    body = HashingVectorizer(n_features=2**16, alternate_sign=False, dtype=np.float32, norm=None,
                             token_pattern=r"(?u)\b[^\W\d_]{3,}\b").transform(documents())
    body.data = np.log1p(body.data)
    return sparse.hstack([normalize(words), normalize(body)], format="csr"), style


def representations(prompts):
    # Optional reuse of the frozen, row-wise MiniLM transform, never a fitted router.
    p, f, meta = DATA / "prompts.json", DATA / "features.npy", DATA / "features.json"
    if all(x.exists() for x in (p, f, meta)):
        stamp = read_json(meta)
        if (stamp == {"prompts": digest(p), "revision": ENCODER, "batch": 64,
                      "pooling": "mean-mask-256-length-v1", "hash": digest(f)}
                and read_json(p) == prompts):
            return np.load(f)
    encoder_assets()
    unique = sorted(set(prompts))
    ids = {text: i for i, text in enumerate(unique)}
    return encode_prompts(unique, ENCODING)[[ids[t] for t in prompts]]


def split(keys, train, test):
    def key(r):
        return r.dataset_id, r.split, r.record_index, r.prompt

    fit = {key(r) for r in train}
    held = {key(r) for r in test}
    if (fit | held != set(keys) or {k[3] for k in fit} & {k[3] for k in held}):
        raise ValueError("Incomplete split or prompt overlap")
    # Quarantine training variants of ambiguous source IDs, never drop a test prompt.
    ids = {k[:3] for k in held}
    excluded = {k for k in fit if k[:3] in ids}
    return (np.array([i for i, k in enumerate(keys) if k in fit and k not in excluded]),
            np.array([i for i, k in enumerate(keys) if k in held]),
            sorted(k[:3] for k in excluded))


def prepare():
    benchmark_assets()
    loader = official()
    names = loader.filters["models"]
    records = compact_records(loader)
    keys, by_id, allowed = index_records(records, names)
    if (len(records) != 161520 or len(keys) != 12448 or len(names) != 13
            or set(names) != {r.model_name for r in records}
            or {k[0] for k in keys} != set(loader.filters["datasets"])):
        raise ValueError("Wrong dataset or model coverage")
    prompts = [k[3] for k in keys]
    x = representations(prompts)
    words, style = lexical(prompts)
    for seed in SEEDS:
        tr, te = loader.split_by_dataset_then_prompt(
            records, train_ratio=0.7, random_seed=seed, ood_datasets=[]
        )
        fit, held, excluded = split(keys, tr, te)
        if len(held) != SIZE:
            raise ValueError("Unexpected held-out size")
        y, cost = training_arrays([keys[i] for i in fit], by_id, names)
        folder = CACHE / str(seed)
        folder.mkdir(parents=True, exist_ok=True)
        np.savez(folder / "train.npz", seed=seed, models=names, x=x[fit], style=style[fit],
                 task=[keys[i][0] for i in fit], available=allowed[fit], y=y, cost=cost)
        sparse.save_npz(folder / "lexical.npz", words[fit], compressed=False)
        np.savez(folder / "query.npz", x=x[held], style=style[held], available=allowed[held])
        sparse.save_npz(folder / "query_words.npz", words[held], compressed=False)
        joins = [keys[i][:3] for i in held]
        write_json(folder / "join.json", joins)
        write_json(folder / "split.json", {
            "seed": seed, "train": len(fit), "held": len(held), "excluded": excluded,
            "collisions": [k for k, n in Counter(joins).items() if n > 1],
            "split_hash": sha256(b"".join(sha256(prompts[i].encode()).digest() for i in held)).hexdigest(),
            "files": {k: digest(folder / k) for k in
                      ("train.npz", "lexical.npz", "query.npz", "query_words.npz", "join.json")},
        })
        print(f"Seed {seed}  train {len(fit)}  test {len(held)}  excluded {len(excluded)}", flush=True)


if __name__ == "__main__":
    prepare()
