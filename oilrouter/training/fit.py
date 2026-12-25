"""Fit the prompt and response models, retaining only training-fold predictions."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from threadpoolctl import threadpool_limits

from ..model import agreement, confidence
from ..model.calibration import calibrator, estimates
from ..model.prediction import load
from ..storage import BACKBONE, RUN, SEEDS, SIGNALS, digest, read_json, source_hashes, write_json
from . import signals
from .backbone import OUTER, verified


def sources(seed):
    meta = verified(seed)
    base = SIGNALS / str(seed)
    sig = read_json(base / "signals.json")
    if (
        sig["seed"] != seed
        or sig["source"] != signals.signature(seed)
        or sig["arrays"] != digest(base / "signals.npz")
    ):
        raise ValueError("Training reply cache changed")
    return dict(
        seed=seed,
        models=meta["models"],
        train=meta["n"],
        inputs=meta["training"]["inputs"],
        features=digest(base / "signals.json"),
        evidence=digest(BACKBONE / str(seed) / "evidence.json"),
        modules=source_hashes(
            "training/fit.py", "model/calibration.py", "model/confidence.py", "model/agreement.py"
        ),
    )


def fit(seed):
    with threadpool_limits(1):
        stamp = sources(seed)
        names, d, batch = load(seed)
        n, m = d.y.shape
        with np.load(SIGNALS / str(seed) / "signals.npz") as data:
            features, pairs = data["text"], data["relation"]
        if (
            names != stamp["models"]
            or n != stamp["train"]
            or features.shape[:2] != (n, m)
            or pairs.shape[:3] != (n, m, m)
        ):
            raise ValueError("Inconsistent training inputs")
        folder = RUN / str(seed)
        folder.mkdir(parents=True, exist_ok=True)
        group, fold = np.full(n, -1, int), np.full(n, -1, int)
        neutral, cautious, cost, observed = np.empty((4, n, m))
        valid = np.zeros((n, m), bool)
        links = np.empty((n, m, m))
        samples = []
        for f in [*range(OUTER), -1]:
            filename = "full.npz" if f < 0 else f"outer-{f}.npz"
            with np.load(BACKBONE / str(seed) / filename) as data:
                tr = data["train"]
                cal = calibrator(d, batch.x.style, data, tr)
                mask = np.zeros(n, bool)
                mask[tr] = True
                trees = [
                    confidence.train(d, features, np.flatnonzero(mask & (d.task == t)), seed)
                    for t in np.unique(d.task)
                ]
                pairs_fit = agreement.fit_regions(d, pairs, mask)
                if f < 0:
                    if not np.array_equal(tr, np.arange(n)):
                        raise ValueError("Incomplete training support")
                    break
                ix = data["valid"]
                if (fold[ix] >= 0).any() or not np.array_equal(
                    np.sort(np.r_[tr, ix]), np.arange(n)
                ):
                    raise ValueError("Fold overlap")
                group[ix], fold[ix] = data["valid_g"], f
                neutral[ix], cautious[ix], cost[ix], valid[ix] = estimates(
                    cal, batch.x.style[ix], group[ix], data["scores"], d.available[ix], d.ref
                )
                links[ix] = agreement.evidence(pairs_fit, group[ix], pairs[ix])
                for g, tree in enumerate(trees):
                    rows = ix[group[ix] == g]
                    observed[rows] = confidence.corrections(tree, features[rows])
                samples.append([t["distribution"] for t in trees])
        if (fold < 0).any() or not valid.any(1).all() or stamp != sources(seed):
            raise ValueError("Incomplete or changed training split")
        np.savez(
            folder / "folds.npz",
            group=group,
            fold=fold,
            neutral=neutral,
            cautious=cautious,
            cost=cost,
            valid=valid,
            observed=observed,
            links=links,
        )
        write_json(
            folder / "model.json",
            dict(
                source=stamp,
                cal=cal,
                trees=trees,
                agreement=pairs_fit,
                distributions=samples,
                folds=digest(folder / "folds.npz"),
            ),
        )
        print("Fitted", seed, n, "training prompts", flush=True)


def train(workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(fit, SEEDS))
