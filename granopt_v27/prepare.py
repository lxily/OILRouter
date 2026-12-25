"""Build independent training and export files from the official split."""
from collections import Counter
from hashlib import sha256

import numpy as np
from scipy import sparse

from granopt.assets import benchmark_assets
from granopt.common import LOCAL, SEEDS, digest, write_json
from granopt.data import compact_records, index_records, official, training_arrays
from granopt_v26.prepare import SIZE, lexical, representations, split
from .forms import fields

CACHE = LOCAL / "v27"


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
    tags = fields(prompts)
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
        np.savez(folder / "train.npz", seed=seed, models=names, x=x[fit], tags=tags[fit], style=style[fit],
                 task=[keys[i][0] for i in fit], available=allowed[fit], y=y, cost=cost)
        sparse.save_npz(folder / "lexical.npz", words[fit], compressed=False)
        np.savez(folder / "query.npz", x=x[held], tags=tags[held], style=style[held], available=allowed[held])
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
