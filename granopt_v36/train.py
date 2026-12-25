"""Compute paired out-of-fold traces and freeze the training choices."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from threadpoolctl import threadpool_limits

from granopt.common import ROOT, SEEDS, digest, read_json, write_json
from granopt_v27.predict import load
from granopt_v27.train import OUTER
from granopt_v35.core import measures
from .config import CONFIG, Catalog
from .fit import RUN, sources
from .policy import adapt, compromise, frontier, schedule, validate_path


def evidence(seed, model):
    path = RUN / str(seed)
    if model["source"] != sources(seed) or model["folds"] != digest(path / "folds.npz"):
        raise ValueError("Fit or training data changed")
    return dict(model=digest(path / "model.json"), config=digest(CONFIG),
                source={name: digest(ROOT / "granopt_v36" / name)
                        for name in ("config.py", "train.py", "policy.py")})


def select(cfg, d, data, model):
    shape = (len(cfg.profiles), len(cfg.rates), len(d.task))
    ids, bills = np.full(shape, -1, np.int16), np.zeros(shape)
    group, fold = data["group"], data["fold"]
    regions = len(model["trees"])
    for f in range(OUTER):
        i = np.flatnonzero(fold == f)
        inputs = [data[k][i] for k in ("neutral", "cautious", "cost", "valid", "group")]
        for j, profile in enumerate(cfg.profiles.values()):
            plan = schedule(cfg, profile, *inputs, model["distributions"][f])
            picked, paid = validate_path(profile, plan, data["observed"][i], data["links"][i], d.cost[i])
            ids[j][:, i], bills[j][:, i] = picked, paid
    choices, selected, price = adapt(cfg, d, group, fold, ids, bills, regions)
    # The pure cost endpoint is identical across all profiles.
    def flatten(basic, adaptive):
        return np.concatenate([*basic[:, :-1], adaptive[:-1], basic[0, -1:]])
    metrics = measures(d, flatten(ids, selected), flatten(bills, price))
    quality, usd = metrics["quality"], metrics["cost"]
    names = list(cfg.points)
    keep = frontier(quality, usd)
    presets = {k: names[compromise(quality, usd, w)] for k, w in cfg.spec["preferences"].items()}
    return dict(choices=choices.tolist(), presets=presets, frontier=[names[i] for i in keep],
                validation={k: dict(accuracy=a, usd=c) for k, a, c in zip(names, quality, usd, strict=True)})


def learn(seed):
    with threadpool_limits(1):
        path = RUN / str(seed)
        model = read_json(path / "model.json")
        stamp = evidence(seed, model)
        cfg = Catalog.load()
        _, d, _ = load(seed)
        with np.load(path / "folds.npz") as z:
            policy = select(cfg, d, dict(z), model)
        if stamp != evidence(seed, model):
            raise ValueError("Training state changed")
        write_json(path / "policy.json", dict(seed=seed, source=stamp, **policy))
        print("Selected", seed, len(policy["frontier"]), "training points", policy["presets"], flush=True)


def train(workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(learn, SEEDS))


if __name__ == "__main__":
    train(5)
