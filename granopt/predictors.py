"""Generate model actions using only features and eligibility at prediction time."""

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.model_selection import StratifiedKFold

from .data import reference


def folds(tasks, n, seed):
    # The upstream adapter has already collapsed each (dataset, prompt) group.
    if np.unique(tasks, return_counts=True)[1].min() < n:
        raise ValueError("Too few distinct prompts per task for stratification")
    return StratifiedKFold(n, shuffle=True, random_state=seed).split(tasks, tasks)


class Partitioner:
    def __init__(self, k, seed, n_init):
        self.k, self.seed, self.n_init = k, seed, n_init

    def fit(self, x):
        self.centers = (
            KMeans(n_clusters=self.k, random_state=self.seed, n_init=self.n_init, algorithm="lloyd")
            .fit(x[:, :-1])
            .cluster_centers_
        )
        return self

    def assign(self, x):
        return assign(x, self.centers)


def assign(x, centers):
    return euclidean_distances(x[:, :-1].astype(float), centers.astype(float), squared=True).argmin(
        axis=1
    )


@dataclass
class Predictor:
    coef: np.ndarray
    bias: np.ndarray
    ref_cost: float

    @staticmethod
    def inputs(x):
        z = np.array(x, dtype=float, copy=True)
        z[:, -1] /= 5
        return z

    @classmethod
    def fit(cls, train, alpha):
        # Fit independent outputs together only where observed-row masks agree.
        z = cls.inputs(train.x)
        m = train.y.shape[1]
        coef = np.zeros((2 * m, z.shape[1]))
        bias = np.zeros(2 * m)
        ref = reference(train.available, train.ref)
        c0 = max(1e-9, float(train.cost[np.arange(len(ref)), ref].mean()))
        masks, group = np.unique(train.available.T, axis=0, return_inverse=True)
        for i, rows in enumerate(masks):
            cols = np.flatnonzero(group == i)
            targets = np.r_[cols, cols + m]
            if not rows.any():
                bias[cols + m] = np.log1p(1000 * c0)
                continue
            y = train.y[rows][:, cols]
            cost = np.maximum(train.cost[rows][:, cols], 0)
            model = Ridge(alpha=alpha, solver="cholesky").fit(
                z[rows], np.column_stack((y, np.log1p(1000 * cost)))
            )
            coef[targets], bias[targets] = model.coef_, model.intercept_
        return cls(coef, bias, c0)

    def actions(self, x, available, penalties):
        values = self.inputs(x) @ self.coef.T + self.bias
        q, log_cost = np.split(values, 2, axis=1)
        cost = np.expm1(np.clip(log_cost, 0, 30)) / 1000
        return np.stack(
            [
                np.where(available, np.clip(q, 0, 1) - p * cost / self.ref_cost, -np.inf).argmax(
                    axis=1
                )
                for p in penalties
            ],
            axis=1,
        )


def cross_fit(train, cfg, seed):
    out = np.empty((len(train.x), len(cfg["penalties"])), dtype=int)
    for fit, val in folds(train.task, cfg["inner_folds"], seed):
        model = Predictor.fit(train.take(fit), cfg["ridge_alpha"])
        out[val] = model.actions(train.x[val], train.available[val], cfg["penalties"])
    return out


def actions(available, ref, predicted=None):
    fallback = reference(available, ref)
    fixed = np.where(available, np.arange(available.shape[1]), fallback[:, None])
    if predicted is None:
        return fixed
    if not np.take_along_axis(available, predicted, axis=1).all():
        raise ValueError("Predictor selected an unavailable model")
    return np.column_stack((fixed, predicted))
