"""Fit the shared quality, cost and reply predictors once per seed."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from threadpoolctl import threadpool_limits

from granopt.common import OUT, ROOT, SEEDS, digest, read_json, write_json
from granopt_v27.predict import load
from granopt_v27.train import OUTER, RUN as BASE, verified
from granopt_v35 import agree, confidence, signals
from granopt_v35.core import Settings, calibrator, predict_prices

RUN = OUT / "v36"

# Fixed model parameters. Prices, stopping rules and preferences are independent
# of the expensive fits, so a policy sweep can reuse them without retraining.
PARAMS = dict(
    regularization=[1, 64], single=dict(joint=.5, caution=2),
    probe=dict(ridge=2, pooled=.5),
    reply=dict(iterations=64, leaves=12, ridge=12, folds=3, smoothing=32),
    agreement=dict(prior=16, ridge=.1, discount=.5),
)
MODEL = Settings(PARAMS, [])
NEUTRAL = Settings(dict(PARAMS, single=dict(joint=.5, caution=0)), [])


def estimates(head, style, group, x, allowed, ref):
    """Two endpoints of the affine uncertainty penalty used by every profile."""
    neutral, cost, valid = predict_prices(NEUTRAL, head, style, group, x, allowed, ref)
    cautious, _, _ = predict_prices(MODEL, head, style, group, x, allowed, ref)
    return neutral[-1], cautious[-1], cost, valid


def sources(seed):
    meta = verified(seed)
    base = signals.RUN / str(seed)
    sig = read_json(base / "signals.json")
    if (sig["seed"] != seed or sig["source"] != signals.signature(seed)
            or sig["arrays"] != digest(base / "signals.npz")):
        raise ValueError("Training reply cache changed")
    files = ("granopt_v27/calibrate.py", "granopt_v28/difficulty.py", "granopt_v28/market.py",
             "granopt_v29/transfer.py", "granopt_v36/fit.py",
             *(f"granopt_v35/{n}.py" for n in ("core", "probe", "confidence", "agree")))
    return dict(seed=seed, models=meta["models"], train=meta["n"], inputs=meta["training"]["inputs"],
                features=digest(base / "signals.json"), evidence=digest(BASE / str(seed) / "evidence.json"),
                modules={p: digest(ROOT / p) for p in files})


def fit(seed):
    with threadpool_limits(1):
        stamp = sources(seed)
        names, d, batch = load(seed)
        n, m = d.y.shape
        with np.load(signals.RUN / str(seed) / "signals.npz") as data:
            features, pairs = data["text"], data["relation"]
        if (names != stamp["models"] or n != stamp["train"] or features.shape[:2] != (n, m)
                or pairs.shape[:3] != (n, m, m)):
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
            with np.load(BASE / str(seed) / filename) as data:
                tr = data["train"]
                cal = calibrator(MODEL, d, batch.x.style, data, tr)
                mask = np.zeros(n, bool)
                mask[tr] = True
                trees = [confidence.train(MODEL, d, features, np.flatnonzero(mask & (d.task == t)), seed)
                         for t in np.unique(d.task)]
                pairs_fit = agree.fit_regions(MODEL, d, pairs, mask)
                if f < 0:
                    if not np.array_equal(tr, np.arange(n)):
                        raise ValueError("Incomplete training support")
                    break
                ix = data["valid"]
                if ((fold[ix] >= 0).any()
                        or not np.array_equal(np.sort(np.r_[tr, ix]), np.arange(n))):
                    raise ValueError("Fold overlap")
                group[ix], fold[ix] = data["valid_g"], f
                neutral[ix], cautious[ix], cost[ix], valid[ix] = estimates(
                    cal, batch.x.style[ix], group[ix], data["scores"], d.available[ix], d.ref)
                links[ix] = agree.evidence(pairs_fit, group[ix], pairs[ix])
                for g, tree in enumerate(trees):
                    rows = ix[group[ix] == g]
                    observed[rows] = confidence.corrections(tree, features[rows])
                samples.append([t["distribution"] for t in trees])
        if (fold < 0).any() or not valid.any(1).all() or stamp != sources(seed):
            raise ValueError("Incomplete or changed training split")
        np.savez(folder / "folds.npz", group=group, fold=fold, neutral=neutral, cautious=cautious,
                 cost=cost, valid=valid, observed=observed, links=links)
        write_json(folder / "model.json", dict(source=stamp, cal=cal, trees=trees, agreement=pairs_fit,
                   distributions=samples, folds=digest(folder / "folds.npz")))
        print("Fitted", seed, n, "training prompts", flush=True)


def train(workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(fit, SEEDS))


if __name__ == "__main__":
    train(5)
