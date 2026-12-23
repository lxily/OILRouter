"""Select training exemplars under per-task quotas and fit global kernel corrections."""

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge

from granopt.predictors import actions


def grouped_folds(data, seed, maximum, folds=3):
    """Stress test only. All examples of a within-task topic stay on one side."""
    out = np.full(len(data.task), -1, int)
    groups = np.full_like(out, -1)
    offset = 0
    for g, task in enumerate(np.unique(data.task)):
        ix = np.flatnonzero(data.task == task)
        x = data.x[ix, :-1]
        k = min(maximum, max(2 * folds, round(len(x) / 50)), len(np.unique(x, axis=0)))
        if k < folds:
            raise ValueError("Too few distinct prompts for the topic stress test")
        labels = KMeans(k, n_init=3, random_state=seed + 901 + g, max_iter=80).fit_predict(x)
        sizes = np.bincount(labels, minlength=k)
        bucket = np.zeros(folds, int)
        for j in np.argsort(-sizes, kind="stable"):
            idx = ix[labels == j]
            h = int(bucket.argmin())
            out[idx] = h
            bucket[h] += len(idx)
            groups[idx] = offset + j
        if min(bucket) == 0:
            raise ValueError("Empty held-out task")
        offset += k
    if min(out) < 0:
        raise ValueError("Incomplete grouping")
    return [(np.flatnonzero(out != f), np.flatnonzero(out == f)) for f in range(folds)], groups


def greedy_cover(cosine, count, threshold, bonus):
    """Greedy maximization of summed nearest similarity and a coverage bonus."""
    if not 0 < count <= cosine.shape[1] or bonus < 0:
        raise ValueError("Invalid candidate pool")
    utility = np.maximum(cosine, 0)
    utility += bonus * (cosine >= threshold)
    # Transpose to keep each candidate's marginal gain contiguous.
    u = np.ascontiguousarray(utility.T)
    best = np.zeros(u.shape[1], u.dtype)
    buf = np.empty_like(u)
    selected = []
    for _ in range(count):
        np.subtract(u, best, out=buf)
        np.maximum(buf, 0, out=buf)
        marginal = buf.sum(axis=1, dtype=np.float64)
        marginal[selected] = -np.inf
        j = int(marginal.argmax())
        selected.append(j)
        np.maximum(best, u[j], out=best)
    return np.array(selected)


def dictionaries(x, task, cfg, seed):
    """Both designs use the same candidate pool and the same per-type cardinality."""
    reps = {"random": [], "cover": []}
    for g, t in enumerate(np.unique(task)):
        ids = np.flatnonzero(task == t)
        rng = np.random.default_rng([seed, 9803, g])
        pool = rng.permutation(ids)[: cfg["pool"]]
        k = min(
            len(pool), int(np.clip(round(np.sqrt(len(ids))), cfg["quota_min"], cfg["quota_max"]))
        )
        samples = greedy_cover(x[ids] @ x[pool].T, k, cfg["cosine"], cfg["bonus"])
        reps["cover"].extend(pool[samples])
        reps["random"].extend(pool[:k])
    return {k: np.array(v) for k, v in reps.items()}


def affinity(x, anchors, power):
    # Global dictionary. No classification boundary on which examples may contribute.
    sim = np.clip(x[:, :-1] @ anchors.T, 0, 1)
    support = sim.max(axis=1)
    phi = np.power(sim, power)
    phi /= np.maximum(1e-8, np.linalg.norm(phi, axis=1, keepdims=True))
    return phi.astype(np.float64), support


def residuals(train, z, heads):
    """Use the remaining per-model errors of the V6 heads as training targets."""
    _, labels, n = np.unique(train.task, return_inverse=True, return_counts=True)
    mu, base, _, dq, dc = heads.predict_parts(train.x, z, labels)
    obs = actions(train.available, train.ref)
    bill = np.take_along_axis(train.cost, obs, axis=1)[:, train.ref].sum()
    y = np.where(train.available, train.y - mu - dq, 0)
    c = train.cost * (len(n) * n[labels, None] / bill)
    c = np.where(train.available, c - base - dc, 0)
    return np.column_stack((y, c))


@dataclass
class Local:
    anchors: np.ndarray
    coef: np.ndarray
    power: float
    threshold: float

    @classmethod
    def fit(cls, x, ids, target, cfg):
        anchors = x[ids, :-1].copy()
        phi, _ = affinity(x, anchors, cfg["power"])
        fit = Ridge(alpha=cfg["ridge"], fit_intercept=False, solver="cholesky").fit(phi, target)
        return cls(anchors, fit.coef_.T, cfg["power"], cfg["cosine"])

    def apply(self, parts, x):
        phi, support = affinity(x, self.anchors, self.power)
        # Reduce reliance on exemplar-specific corrections outside their support.
        shrink = np.clip((support - self.threshold + 0.25) / 0.4, 0.0, 1.0)
        dq, dc = np.split((phi @ self.coef) * shrink[:, None], 2, axis=1)
        corrected = parts.copy()
        corrected[3] += dq
        corrected[4] += dc
        return corrected, support


def fit_locals(data, z, heads, cfg, seed):
    ids = dictionaries(data.x[:, :-1], data.task, cfg, seed)
    residual = residuals(data, z, heads)
    return {k: Local.fit(data.x, v, residual, cfg) for k, v in ids.items()}


def infer(engine, x, mat, z):
    gate, heads, local = engine
    groups = gate.assign(mat)
    parts = {"base": heads.predict_parts(x, z, groups)}
    support = {}
    for name, model in local.items():
        parts[name], support[name] = model.apply(parts["base"], x)
    return groups, parts, support
