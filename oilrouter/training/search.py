"""Fit cost and substitution effects, then a decision to stop on paid prefixes."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from ..config import Search
from ..data import task_weights
from ..model.confidence import distill
from ..model.feedback import Feedback
from ..model.ranking import features as ranking_features
from ..search import Batch, Evidence, search
from ..storage import SIGNALS, SIZE
from .backbone import OUTER


def components(data, rows):
    return Batch(
        *(data[k][rows] for k in ("neutral", "cautious", "cost", "valid", "group"))
    ), Evidence(
        data["observed"][rows],
        data["text"][rows],
        data["links"][rows],
        data["relation"][rows] if "relation" in data else None,
    )


def trajectories(d, data, model):
    """Follow the unmodified policy. No answer features from the suffix enter X."""
    n = len(d.task)
    count = np.zeros_like(d.cost)
    scale = SIZE / n / (100 * task_weights(d.task))
    cases = []
    rank_rows = []
    # Log-spaced anchors span high and low search penalties independently of the output grid.
    anchors = [
        (Search(8, 0, 1), np.r_[0.0, np.exp2(np.arange(-1, -7, -1))]),
        (Search(4, 1, 1), [0.25]),
    ]
    for profile, rates in anchors:
        for f in range(OUTER):
            idx = np.flatnonzero(data["fold"] == f)
            batch, bank = components(data, idx)
            records = []

            def collect(step, active, rows, chosen, x):
                records.append((step, active, rows, chosen, x))

            p = search(batch, bank, profile, rates, model["distributions"][f], collect=collect)
            if bank.relation is not None:
                col, row = np.nonzero(p.path[:, :, 1] >= 0)
                if len(row):
                    paths = np.unique(np.column_stack((row, p.path[col, row])), axis=0)
                    prior = profile.prior(batch.neutral, batch.cautious)
                    x, i, _, m = ranking_features(
                        batch, bank, prior, paths[:, 0], paths[:, 1:], len(model["trees"])
                    )
                    q = idx[paths[i, 0]]
                    target = d.y[q, m]
                    baseline = np.bincount(i, weights=target) / np.bincount(i)
                    rank_rows.append((x, target - baseline[i] - x[:, 3], q))
            for k in range(profile.calls):
                a, r = np.nonzero(p.path[:, :, k] >= 0)
                np.add.at(count, (idx[r], p.path[a, r, k]), 1)
            for step, active, rows, chosen, x in records:
                i = idx[rows]
                col = active // len(idx)
                suffix = p.path[col, rows, step:]
                paid = np.where(suffix >= 0, d.cost[i[:, None], suffix], 0.0).sum(1)
                y = (
                    d.y[i, p.winner[col, rows]]
                    - d.y[i, chosen]
                    - np.asarray(rates)[col] * scale[i] * paid
                )
                cases.append((x, y, i))
    return count, tuple(np.concatenate(x) for x in zip(*cases)), rank_rows


def adjustments(d, data, count, train):
    """Shrink selected-call price residuals and cross-model evidence by region."""
    names = np.unique(d.task)
    shape = (len(names), d.y.shape[1])
    typical, intercept, slope = np.zeros((3, *shape))
    location = np.zeros((*shape, 2))
    spread = np.ones_like(location)
    effect = np.zeros((*shape, 2, shape[1]))
    scale = SIZE / len(d.task) / (100 * task_weights(d.task))
    for g in range(len(names)):
        ix = np.flatnonzero(train & (data["group"] == g))
        if not len(ix):
            continue
        valid = data["valid"][ix] & d.available[ix]
        mass = valid.sum(0).clip(1)
        pred = data["cost"][ix]
        actual = d.cost[ix] * scale[ix, None]
        err = np.where(valid, actual - pred, 0.0)
        center = typical[g] = (pred * valid).sum(0) / mass
        delta = pred - center
        # All eligible rows contribute, with extra weight on models selected by the anchor sweep.
        weights = (1 + count[ix]) * valid
        total = weights.sum(0)
        bias = (weights * err).sum(0) / (total + 64)
        trend = (weights * delta * (err - bias)).sum(0) / (
            (weights * delta**2).sum(0) + 16 * center**2 + 1.0e-10
        )
        intercept[g] = bias.clip(-0.4 * center, 0.8 * center)
        slope[g] = trend.clip(-0.75, 0.5)

        # Learn the change in j's relative advantage when i's reply is observed.
        residual = np.where(valid, d.y[ix] - data["neutral"][ix], 0.0)
        residual = np.where(
            valid,
            residual - residual.sum(1, keepdims=True) / valid.sum(1, keepdims=True).clip(1),
            0.0,
        )
        residual = np.where(valid, residual - residual.sum(0) / mass, 0.0)
        x = np.stack([data["observed"][ix], data["text"][ix, :, 3]], axis=-1)
        mu = location[g] = (x * valid[:, :, None]).sum(0) / mass[:, None]
        x = (x - mu) * valid[:, :, None]
        sd = spread[g] = np.maximum(np.sqrt((x * x).sum(0) / mass[:, None]), [0.04, 0.25])
        x = (x / sd).clip(-3, 3)
        for j in range(shape[1]):
            a = x[:, j]
            effect[g, j] = np.linalg.solve(a.T @ a + np.eye(2) * 256, a.T @ residual)
            effect[g, j, :, j] = 0.0
    return {
        k: a.tolist()
        for k, a in dict(
            typical=typical,
            intercept=intercept,
            slope=slope,
            location=location,
            spread=spread,
            effect=effect,
        ).items()
    }


def fit_ranker(examples, train, seed):
    x, y, ids = examples
    use = train[ids]
    weight = 1 / np.bincount(ids[use])[ids[use]]
    learner = HistGradientBoostingRegressor(
        max_iter=72,
        learning_rate=0.06,
        max_leaf_nodes=12,
        min_samples_leaf=110,
        l2_regularization=20,
        early_stopping=False,
        random_state=seed,
    )
    learner.fit(x[use], y[use], sample_weight=weight / weight.mean())
    return distill(learner)


def fit(seed, d, data, model, use_ranker=False):
    with np.load(SIGNALS / str(seed) / "signals.npz") as signals:
        data["text"] = signals["text"]
        if use_ranker:
            data["relation"] = signals["relation"]
    count, (x, y, ids), ranking = trajectories(d, data, model)
    if use_ranker:
        ranking = tuple(np.concatenate(a) for a in zip(*ranking))
    weights = np.bincount(ids)[ids] ** -0.5
    folds = []
    trees = []
    for f in range(OUTER):
        train = data["fold"] != f
        mask = train[ids]
        learner = HistGradientBoostingRegressor(
            max_iter=65,
            max_leaf_nodes=10,
            min_samples_leaf=150,
            learning_rate=0.07,
            l2_regularization=22,
            early_stopping=False,
            random_state=seed + f,
        )
        learner.fit(x[mask], y[mask], sample_weight=weights[mask] / weights[mask].mean())
        tree = distill(learner)
        obj = dict(adjustments=adjustments(d, data, count, train), trees=[tree])
        if use_ranker:
            obj["ranker"] = fit_ranker(ranking, train, seed)
        head = Feedback.load(obj)
        # Check the portable numeric representation against the training estimator.
        check = x[~mask][:512]
        np.testing.assert_allclose(
            head.trees[0].predict(check), learner.predict(check), atol=1.0e-12
        )
        folds.append(head)
        trees.append(tree)
    all_rows = data["fold"] >= 0
    final = dict(adjustments=adjustments(d, data, count, all_rows), trees=trees)
    if use_ranker:
        final["ranker"] = fit_ranker(ranking, all_rows, seed)
    return final, folds


def evaluate(d, data, model, profile, rates, heads):
    shape = (len(rates), len(d.task))
    chosen = np.full(shape, -1, np.int16)
    bills = np.zeros(shape)
    for f, head in enumerate(heads):
        rows = np.flatnonzero(data["fold"] == f)
        for i in np.array_split(rows, max(1, (len(rows) + 639) // 640)):
            batch, bank = components(data, i)
            p = search(batch, bank, profile, rates, model["distributions"][f], head)
            chosen[:, i] = p.winner
            bills[:, i] = p.bills(d.cost[i])
    return chosen, bills
