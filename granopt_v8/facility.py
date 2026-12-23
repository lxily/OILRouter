"""Macro-weighted facility location under a fixed total budget and task reservations."""

import heapq
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import Ridge

from granopt.data import task_weights
from granopt.predictors import folds
from granopt_v6.bank import signals
from granopt_v7.semantics import greedy_cover


def targets(data, cfg):
    """Model advantages and relative log bills. Absent models have neutral targets."""
    mask = data.available
    if not mask.any(axis=1).all():
        raise ValueError("No eligible model")

    def contrasts(array, scale):
        values = np.where(mask, array, 0.0)
        mean = values.sum(axis=1, keepdims=True) / mask.sum(axis=1, keepdims=True)
        return np.where(mask, (values - mean) / scale, 0)

    bill = np.log1p(np.where(mask, data.cost, 0) / cfg["bill_scale"])
    return np.hstack(
        [contrasts(data.y, cfg["quality_bandwidth"]), contrasts(bill, cfg["cost_bandwidth"])]
    )


@dataclass
class Profile:
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    bias: np.ndarray

    @classmethod
    def fit(cls, x, z, y, alpha):
        xx = signals(x, z)
        mu = xx.mean(axis=0)
        scale = np.ones(xx.shape[1])
        scale[-z.shape[1] :] = 0.10 / np.maximum(1e-6, xx[:, -z.shape[1] :].std(axis=0))
        fit = Ridge(alpha=alpha, solver="cholesky").fit(np.clip((xx - mu) * scale, -1, 1), y)
        return cls(mu, scale, fit.coef_.T, fit.intercept_)

    def predict(self, x, z):
        return np.clip((signals(x, z) - self.mean) * self.scale, -1, 1) @ self.coef + self.bias


def crossfit(data, z, seed, cfg):
    # Every training request is encoded by a regressor fit without that request.
    y = targets(data, cfg)
    pred = np.full_like(y, np.nan)
    for a, b in folds(data.task, cfg["crossfit"], seed + 251):
        reg = Profile.fit(data.x[a], z[a], y[a], cfg["profile_ridge"])
        pred[b] = reg.predict(data.x[b], z[b])
    if not np.isfinite(pred).all():
        raise ValueError("Invalid out-of-fold profile")
    return Profile.fit(data.x, z, y, cfg["profile_ridge"]), pred


def similarity(x, y):
    norm = np.square(x).sum(1)[:, None] + np.square(y).sum(1)
    return np.exp(-np.maximum(0, norm - 2 * (x @ y.T)) / x.shape[1])


def select(values, mandatory, budget):
    """Lazy greedy. Rows are facilities and columns are weighted demand points."""
    n = values.shape[0]
    mandatory = np.asarray(mandatory, dtype=int)
    if (
        not len(mandatory) <= budget <= n
        or len(np.unique(mandatory)) != len(mandatory)
        or (mandatory < 0).any()
        or (mandatory >= n).any()
        or not np.isfinite(values).all()
    ):
        raise ValueError("Invalid facility instance")
    chosen = mandatory.tolist()
    reserved = set(chosen)
    best = np.zeros(values.shape[1], dtype=values.dtype)
    for j in chosen:
        np.maximum(best, values[j], out=best)

    def marginal(j):
        return float(np.maximum(values[j] - best, 0).sum(dtype=np.float64))

    # Once coverage increases, all old marginal gains are upper bounds.
    heap = [(-marginal(j), j, len(chosen)) for j in range(n) if j not in reserved]
    heapq.heapify(heap)
    while len(chosen) < budget:
        _, j, stamp = heapq.heappop(heap)
        if stamp != len(chosen):
            heapq.heappush(heap, (-marginal(j), j, len(chosen)))
            continue
        chosen.append(j)
        np.maximum(best, values[j], out=best)
    return np.array(chosen, dtype=int)


def shortlist(x, task, seed, cfg):
    """Keep the V7 candidate pool, total size and a protected prefix for each task."""
    sites = []
    mandatory = []
    legacy = []
    for g, t in enumerate(np.unique(task)):
        ids = np.flatnonzero(task == t)
        pool = np.random.default_rng([seed, 9803, g]).permutation(ids)[: cfg["pool"]]
        k = min(
            len(pool), int(np.clip(round(np.sqrt(len(ids))), cfg["quota_min"], cfg["quota_max"]))
        )
        length = min(len(pool), int(np.ceil(cfg["shortlist_factor"] * k)))
        floor = min(k, max(cfg["quota_min"], int(np.ceil(k * cfg["reserve_fraction"]))))
        order = greedy_cover(x[ids] @ x[pool].T, length, cfg["cosine"], cfg["bonus"])
        mandatory.extend(range(len(sites), len(sites) + floor))
        sites.extend(pool[order])
        legacy.extend(pool[order[:k]])
    return np.asarray(sites), mandatory, np.asarray(legacy)


def locate(x, task, profiles, seed, cfg):
    sites, reserve, legacy = shortlist(x, task, seed, cfg)
    cos = x[sites] @ x.T
    text = np.maximum(cos - cfg["text_floor"], 0)
    text += cfg["bonus"] * (cos >= cfg["cosine"])
    w = task_weights(task).astype(np.float32)

    def choose(affinity, required=reserve, weights=w):
        # No reward for covering the exemplars themselves.
        affinity[np.arange(len(sites)), sites] = 0
        return sites[select(affinity * weights, required, len(legacy))]

    adaptive = choose(text)
    cap = similarity(profiles[sites].astype(np.float32), profiles.astype(np.float32))
    values = text + cfg["capability_weight"] * cap
    joint = choose(values)
    # Measure training coverage without counting a representative's self-match.
    previous = np.isin(sites, legacy)
    cos[np.arange(len(sites)), sites] = -1
    covered = cos[previous].max(axis=0) >= cfg["cosine"]
    _, g, n = np.unique(task, return_inverse=True, return_counts=True)
    underserved = (np.bincount(g, weights=covered) / n < cfg["protect_below"])[g]
    keep = previous & underserved[sites]
    required = np.union1d(reserve, np.flatnonzero(keep))
    weights = w.copy()
    weights[underserved] *= cfg["underserved_weight"]
    balanced = choose(values, required, weights)
    return {"cover": legacy, "adaptive": adaptive, "joint": joint, "balanced": balanced}
