"""Seed-local expert estimates and context-sensitive shrinkage."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from ..data import Training
from ..storage import CACHE
from .experts import Features


@dataclass
class Batch:
    x: Features
    tags: np.ndarray
    available: np.ndarray

    def take(self, rows):
        return Batch(self.x.take(rows), self.tags[rows], self.available[rows])


def load(seed):
    folder = CACHE / str(seed)
    with np.load(folder / "train.npz") as rec:
        if int(rec["seed"]) != seed:
            raise ValueError("Wrong training seed")
        names = rec["models"].tolist()
        d = Training(
            rec["x"], rec["task"], rec["y"], rec["cost"], rec["available"], names.index("gpt-5")
        )
        x = Features.make(d.x, sparse.load_npz(folder / "lexical.npz"), rec["style"])
        batch = Batch(x, rec["tags"], d.available)
    if any(not np.isfinite(a[d.available]).all() for a in (d.y, d.cost)):
        raise ValueError("Missing training outcomes")
    return names, d, batch


def pooled(fit, query, values, mask, prior, strength):
    """Use the parent posterior when a form or model has no training examples."""
    keys, ix = np.unique(fit, return_inverse=True)
    k = len(keys)
    counts = np.zeros((k + 1, values.shape[1]))
    sums = np.zeros_like(counts)
    np.add.at(counts, ix, mask)
    np.add.at(sums, ix, np.where(mask, values, 0.0))
    which = np.searchsorted(keys, query)
    which = np.where(keys[which.clip(max=k - 1)] == query, which, k)
    return (sums[which] + strength * prior) / (counts[which] + strength)


def estimates(expert, support, query, sim):
    mu, bill, _ = np.split(expert.prior, 3)
    raw, local, clustered = expert.predict(sim)
    size = len(mu)
    prior = expert.prior[: 2 * size]
    obs = expert.residuals[:, : 2 * size] + prior
    ok = np.tile(support.available, (1, 2))

    def group(col, strength, parent):
        return pooled(support.tags[:, col], query.tags[:, col], obs, ok, parent, strength)

    broad = group(0, 8.0, prior)
    fine = group(1, 4.0, broad)
    smooth = group(1, 16.0, broad)
    notation = group(2, 16.0, prior)
    # Learn lengths from the fit region. No fixed character boundaries.
    cuts = np.quantile(support.x.style[:, 0], [0.2, 0.4, 0.6, 0.8])
    a = np.searchsorted(cuts, support.x.style[:, 0])
    b = np.searchsorted(cuts, query.x.style[:, 0])
    short = pooled(a, b, obs, ok, notation, 24.0)
    combined = pooled(
        np.char.add(support.tags[:, 1], a.astype(str)),
        np.char.add(query.tags[:, 1], b.astype(str)),
        obs,
        ok,
        fine,
        12.0,
    )

    def repeat(vec):
        return np.broadcast_to(vec, (len(sim), size))

    return np.stack(
        [
            repeat(mu),
            repeat(bill),
            *np.split(raw, 3, axis=1),
            *np.split(local, 3, axis=1)[:2],
            *np.split(clustered, 3, axis=1)[:2],
            *[
                v
                for pair in (broad, fine, smooth, short, combined)
                for v in np.split(pair, 2, axis=1)
            ],
            repeat(expert.counts),
        ]
    ).astype(np.float32)


def predict(model, support, query, get):
    g = model.gate.assign(query.x.gate)
    values = np.empty((20, *query.available.shape), np.float32)
    for j in np.unique(g):
        rows = np.flatnonzero(g == j)
        expert = model.experts[j]
        tr = expert.rows
        train = support.take(tr)
        for start in range(0, len(rows), 512):
            ix = rows[start : start + 512]
            values[:, ix] = estimates(expert, train, query.take(ix), get(j, ix, tr))
    if not np.isfinite(values).all():
        raise ValueError("Invalid expert estimate")
    return g, values
