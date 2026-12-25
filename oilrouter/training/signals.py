"""Extract text and pairwise features from the training replies for one split."""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ..answers import Context, observe, pairwise
from ..storage import RESPONSES, SEEDS, SIGNALS, digest, source_hashes, write_json


def signature(seed):
    return dict(
        source=source_hashes("answers.py", "benchmark.py", "training/signals.py"),
        input=digest(RESPONSES / str(seed) / "train.jsonl"),
    )


def compute(seed):
    path = SIGNALS / str(seed)
    path.mkdir(exist_ok=True, parents=True)
    stamp = signature(seed)
    text, rel = [], []
    with (RESPONSES / str(seed) / "train.jsonl").open("rb") as f:
        for line in f:
            prompt, raw = json.loads(line)
            context = Context.make(prompt)
            a = [observe(context, s) for s in raw]
            text.append(np.stack([v.features for v in a]))
            rel.append(pairwise(a))
    if stamp != signature(seed):
        raise ValueError("Training inputs changed")
    np.savez(path / "signals.npz", text=np.stack(text), relation=np.stack(rel))
    write_json(
        path / "signals.json", dict(seed=seed, source=stamp, arrays=digest(path / "signals.npz"))
    )
    print("Trained text features", seed, len(text), flush=True)


def train(workers=5):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(compute, SEEDS))
