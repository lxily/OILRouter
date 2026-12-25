"""Train regional experts and generate nested out-of-fold inputs for calibration."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from ..model.experts import Blocks, Model
from ..model.prediction import load, predict
from ..storage import BACKBONE, CACHE, SEEDS, digest, read_json, source_hashes, write_json

OUTER = 3


def signature(seed):
    return {
        "seed": seed,
        "source": source_hashes(
            "benchmark.py",
            "data.py",
            "features.py",
            "model/experts.py",
            "model/prediction.py",
            "training/backbone.py",
        ),
        "inputs": {p: digest(CACHE / str(seed) / p) for p in ("train.npz", "lexical.npz")},
    }


def partition(labels, k, seed):
    fold = np.full(len(labels), -1, int)
    splitter = StratifiedKFold(k, shuffle=True, random_state=seed)
    for j, (_, valid) in enumerate(splitter.split(labels, labels)):
        fold[valid] = j
    for g in np.unique(labels):
        if not np.array_equal(np.unique(fold[labels == g]), np.arange(k)):
            raise ValueError("Each region must span all folds")
    return fold


def fit_predict(seed, d, batch, blocks, tr, va):
    if len(tr) == 0 or len(va) == 0 or np.intersect1d(tr, va).size:
        raise ValueError("Invalid fold")
    model = Model.fit(d, blocks, tr, seed, 4.0)
    return predict(model, batch, batch.take(va), lambda j, rows, s: blocks.get(j, va[rows], s))


def oof(d, batch, blocks, tr, k, seed):
    fold = partition(blocks.groups[tr], k, seed)
    g = np.full(len(tr), -1, int)
    scores = np.empty((20, len(tr), d.available.shape[1]), np.float32)
    for f in range(k):
        ix = np.flatnonzero(fold == f)
        fit, val = tr[fold != f], tr[ix]
        g[ix], scores[:, ix] = fit_predict(seed, d, batch, blocks, fit, val)
    if (g < 0).any():
        raise ValueError("Incomplete fold coverage")
    return g, scores


def learn(seed):
    with threadpool_limits(limits=1):
        before = signature(seed)
        root = BACKBONE / str(seed)
        root.mkdir(parents=True, exist_ok=True)
        names, d, batch = load(seed)
        regions, g = np.unique(d.task, return_inverse=True)
        blocks = Blocks(batch.x, g)
        rows = np.arange(len(g))
        outer = partition(g, OUTER, seed)
        files = ["weights.npz"]
        for f in [-1, *range(OUTER)]:
            full = f < 0
            tr = rows if full else rows[outer != f]
            reg, values = oof(d, batch, blocks, tr, 5 if full else 3, seed + 100 * (f + 1))
            results = dict(train=tr, groups=reg, estimates=values)
            if full:
                Model.fit(d, blocks, rows, seed, 4.0).save(root / "weights.npz")
                file = "full.npz"
            else:
                val = rows[outer == f]
                group, scores = fit_predict(seed, d, batch, blocks, tr, val)
                results.update(valid=val, valid_g=group, scores=scores)
                file = f"outer-{f}.npz"
            np.savez(root / file, **results)
            files.append(file)
            print("Trained", seed, file, flush=True)
        if signature(seed) != before:
            raise ValueError("Training inputs changed")
        write_json(
            root / "evidence.json",
            dict(
                training=before,
                n=len(rows),
                models=names,
                regions=regions.tolist(),
                files={k: digest(root / k) for k in files},
            ),
        )


def verified(seed):
    root = BACKBONE / str(seed)
    meta = read_json(root / "evidence.json")
    if meta["training"] != signature(seed) or any(
        digest(root / p) != h for p, h in meta["files"].items()
    ):
        raise ValueError(f"Stale training state {seed}")
    return meta


def train(workers=5):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(learn, SEEDS))
