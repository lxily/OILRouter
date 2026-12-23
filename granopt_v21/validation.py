"""Cost range diagnostics on training folds only. Kept separate from the decision exporter."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from granopt.common import OUT, SEEDS, read_json
from granopt.data import reference, task_weights
from granopt.experiments import load_training
from granopt_v5.experiment import validated
from granopt_v17.prepare import evidence_path
from granopt_v20.study import validate

from .curve import EXCHANGES, LEGACY, NAMES, PRICES, REGIONAL, shared

RUN = OUT / "v21"
SIZE = 3738


def evaluate(seed, mode):
    data = load_training(seed)
    n = len(data.task)
    w = task_weights(data.task)
    rows = np.arange(n)
    ref = reference(data.available, data.ref)
    bill = data.cost[rows, ref].sum()
    pred = {name: np.full(n, -1, dtype=int) for name in (*PRICES, *REGIONAL)}
    seen = np.zeros(n, int)
    for i in range(3):
        with np.load(evidence_path(seed, mode, i, "outer")) as f:
            ix = f["ix"]
            if np.unique(ix).size != len(ix) or np.any(seen[ix]) or np.any((ix < 0) | (ix >= n)):
                raise ValueError("Invalid fold")
            seen[ix] += 1
            models = shared(
                f["parts"], f["groups"], f["parent"], data.available[ix], data.ref, f["old"]
            )
            for name, model in models.items():
                pred[name][ix] = model
    if not (seen == 1).all():
        raise ValueError("Missing outer validation predictions")
    metrics = {}
    for name, v in pred.items():
        if (v < 0).any() or not data.available[rows, v].all():
            raise ValueError("Invalid training fold route")
        metrics[name] = (100 * (w @ data.y[rows, v]), data.cost[rows, v].sum(), 3)
    for item in validate(seed)["scores"]:
        if item["mode"] == mode and item["tag"] in EXCHANGES:
            metrics[item["tag"]] = (item["accuracy_pct"], item["cost_pct"] * bill / 100, 3)
    if mode == "standard":
        rule = read_json(OUT / "v5" / str(seed) / "policy.json")["selection"][LEGACY]
        old = validated(seed)["validation"][rule]
        metrics[LEGACY] = (100 * old["accuracy"], old["total"], 5)
    return [
        {
            "mode": mode,
            "config": k,
            "seed": seed,
            "accuracy_pct": q,
            "usd_equivalent": c * SIZE / n,
            "folds": folds,
            "train_size": n,
        }
        for k, (q, c, folds) in metrics.items()
    ]


def report():
    RUN.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        frame = pd.DataFrame(
            [r for seed in SEEDS for mode in ("standard", "topic") for r in evaluate(seed, mode)]
        )
    if frame.duplicated(["mode", "config", "seed"]).any() or len(frame) != (
        2 * len(NAMES) - 1
    ) * len(SEEDS):
        raise ValueError("Incomplete diagnostic")
    frame.to_csv(RUN / "validation.csv", index=False)
    summary = frame.groupby(["mode", "config"]).agg(
        accuracy_pct=("accuracy_pct", "mean"),
        usd_equivalent=("usd_equivalent", "mean"),
        min_usd=("usd_equivalent", "min"),
        max_usd=("usd_equivalent", "max"),
    )
    summary.to_csv(RUN / "range.csv")
    print(summary.loc["standard"].loc[list(NAMES)].round(4).to_string())


if __name__ == "__main__":
    report()
