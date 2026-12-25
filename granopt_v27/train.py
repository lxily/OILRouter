"""Produce only out-of-fold predictions for selection, and a full model for export."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.cluster import KMeans
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from granopt.common import ROOT, OUT, SEEDS, digest, read_json, write_json
from granopt_v26.learner import Blocks, Model
from .prepare import CACHE
from .predict import load, predict

RUN = OUT / "v27"
MODES = ("random", "topic")
OUTER = 3


def signature(seed):
    files = ["granopt/data.py", "granopt_v5/context.py", "granopt_v26/prepare.py",
             "granopt_v26/learner.py", "granopt_v27/forms.py", "granopt_v27/prepare.py",
             "granopt_v27/train.py", "granopt_v27/predict.py"]
    return {"seed": seed, "source": {name: digest(ROOT/name) for name in files},
            "inputs": {p: digest(CACHE/str(seed)/p) for p in ("train.npz", "lexical.npz")}}


def partition(x, labels, k, seed, mode):
    fold = np.full(len(labels), -1, int)
    if mode == "random":
        for j, (_, valid) in enumerate(StratifiedKFold(k, shuffle=True, random_state=seed).split(x, labels)):
            fold[valid] = j
    elif mode == "topic":
        for g in np.unique(labels):
            ix = np.flatnonzero(labels == g)
            n = min(len(ix), max(2*k, round(np.sqrt(len(ix)))))
            topics = KMeans(n, n_init=2, random_state=seed+int(g)).fit_predict(x[ix])
            counts = np.bincount(topics)
            sizes = np.zeros(k, int)
            for t in np.argsort(-counts, kind="stable"):
                slot = sizes.argmin()
                fold[ix[topics == t]] = slot
                sizes[slot] += counts[t]
    else:
        raise ValueError("Unknown fold mode")
    for g in np.unique(labels):
        if not np.array_equal(np.unique(fold[labels == g]), np.arange(k)):
            raise ValueError("Each region must span all folds")
    return fold


def fit_predict(seed, d, batch, blocks, tr, va):
    if len(tr) == 0 or len(va) == 0 or np.intersect1d(tr, va).size:
        raise ValueError("Invalid fold")
    model = Model.fit(d, blocks, tr, seed, 4.)
    return predict(model, batch, batch.take(va), lambda j, rows, s: blocks.get(j, va[rows], s))


def oof(d, batch, blocks, tr, mode, k, seed):
    fold = partition(batch.x.x[tr], blocks.groups[tr], k, seed, mode)
    g = np.full(len(tr), -1, int)
    scores = np.empty((20, len(tr), d.available.shape[1]), np.float32)
    for f in range(k):
        ix = np.flatnonzero(fold == f)
        fit, val = tr[fold != f], tr[ix]
        g[ix], scores[:, ix] = fit_predict(seed, d, batch, blocks, fit, val)
    if (g < 0).any():
        raise ValueError("Incomplete fold coverage")
    return g, scores, fold


def learn(seed):
    with threadpool_limits(limits=1):
        before = signature(seed)
        root = RUN/str(seed)
        root.mkdir(parents=True, exist_ok=True)
        names, d, batch = load(seed)
        regions, g = np.unique(d.task, return_inverse=True)
        blocks = Blocks(batch.x, g)
        rows = np.arange(len(g))
        outer = partition(batch.x.x, g, OUTER, seed, "random")
        files = ["weights.npz"]
        for f in [-1, *range(OUTER)]:
            full = f < 0
            tr = rows if full else rows[outer != f]
            results = dict(train=tr)
            for mode in MODES:
                reg, values, folds = oof(d, batch, blocks, tr, mode, 5 if full else 3, seed+100*(f+1))
                results.update({mode+"_g": reg, mode: values, mode+"_fold": folds})
            if full:
                Model.fit(d, blocks, rows, seed, 4.).save(root/"weights.npz")
                file = "full.npz"
            else:
                val = rows[outer == f]
                group, scores = fit_predict(seed, d, batch, blocks, tr, val)
                results.update(valid=val, valid_g=group, scores=scores)
                file = f"outer-{f}.npz"
            np.savez(root/file, **results)
            files.append(file)
            print("Trained", seed, file, flush=True)
        if signature(seed) != before:
            raise ValueError("Training inputs changed")
        write_json(root/"evidence.json", dict(training=before, n=len(rows), models=names,
                   regions=regions.tolist(), files={k:digest(root/k) for k in files}))


def verified(seed):
    root = RUN/str(seed)
    meta = read_json(root/"evidence.json")
    if meta["training"] != signature(seed) or any(
            digest(root/p) != h for p, h in meta["files"].items()):
        raise ValueError(f"Stale training state {seed}")
    return meta


def train(workers=5):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(learn, SEEDS))


if __name__ == "__main__":
    train()
