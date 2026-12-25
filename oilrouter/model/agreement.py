"""Predict the value of agreement relative to each pair's usual similarity."""

import numpy as np

from .confidence import center

PAIR_PRIOR = 16
RIDGE = 0.1
DISCOUNT = 0.5


def fit(d, relation, rows):
    indices = np.flatnonzero(rows)
    ok = d.available[indices]
    n, m = ok.shape
    valid = ok[:, :, None] & ok[:, None, :] & ~np.eye(m, dtype=bool)
    pair = relation[indices]
    # Similarity is a stronger signal for two usually disagreeing models.
    count = valid.sum(0)
    mean = (pair * valid[:, :, :, None]).sum(0) / count.clip(1)[:, :, None]
    global_mean = (mean * count[:, :, None]).sum((0, 1)) / max(1, count.sum())
    w = count / (count + PAIR_PRIOR)
    mu = mean * w[:, :, None] + global_mean * (1.0 - w[:, :, None])
    y = center(d.y[indices], ok)
    y = y - y.sum(0) / ok.sum(0).clip(1)
    z = (pair - mu)[valid]
    target = np.broadcast_to(y[:, :, None], valid.shape)[valid]
    gram = z.T @ z
    gram.flat[:: len(gram) + 1] += RIDGE * np.trace(gram) / len(gram) + 1.0e-5
    beta = np.linalg.solve(gram, z.T @ target)
    return dict(offset=np.einsum("ijd,d->ij", mu, beta).tolist(), weights=beta.tolist())


def fit_regions(d, relation, train):
    return [fit(d, relation, train & (d.task == t)) for t in np.unique(d.task)]


def evidence(heads, g, relation):
    """Training precomputation. The evaluator computes pairs only after both calls."""
    beta = np.asarray([v["weights"] for v in heads])[g]
    expected = np.asarray([v["offset"] for v in heads])[g]
    return np.einsum("nijd,nd->nij", relation, beta) - expected
