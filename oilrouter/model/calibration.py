"""Combine out-of-fold skill and charge predictions into two uncertainty endpoints."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import nnls

from ..data import reference
from ..storage import SIZE

# Corresponding quality and cost columns of the training-only predictor.
QUALITY = [2, 5, 7, 9, 11, 13, 15, 17]
COST = [k + 1 for k in QUALITY]


def relative(a, valid):
    """Remove difficulty common to the eligible models on the same request."""
    return np.where(
        valid,
        a - np.where(valid, a, 0.0).sum(-1, keepdims=True) / valid.sum(-1, keepdims=True).clip(1),
        0.0,
    )


def signals(scores, price):
    cols = COST if price else QUALITY
    terms = scores[cols] - scores[int(price)]
    if not price:
        terms = np.concatenate([terms, scores[4:5]])
    return terms


def coefficients(x, target, valid, prices):
    # Regress differences between candidates, retaining a common bill level for costs.
    if not prices:
        x, target = relative(x, valid), relative(target, valid)
    A = x[:, valid].T.astype(float)
    b = target[valid].astype(float)
    # A nonnegative fit with diagonal regularization shrinks noisy experts.
    noise = np.linalg.norm(b) / np.sqrt(max(1, len(target)))
    eye = np.eye(A.shape[1]) * max(noise, 1.0e-6)
    beta = nnls(np.vstack([A, eye]), np.r_[b, np.zeros(len(eye))])[0]
    return beta / max(1, beta.sum())


def fit_base(data, region, scores):
    regions = np.unique(data.task)
    scale = len(regions) * SIZE / (100 * len(region))
    result = []
    for j, t in enumerate(regions):
        ix = np.flatnonzero(region == j)
        p = scores[:, ix]
        ok = data.available[ix] & (p[19] > 0)
        y = data.y[ix]
        bill = data.cost[ix] * (scale * (data.task == t).sum())
        q = coefficients(signals(p, False), y - p[0], ok, False)
        c = coefficients(signals(p, True), bill - p[1], ok, True)
        # Paired uncertainty is estimated from observed substitutions only.
        h = data.task == t
        outcomes, available = data.y[h], data.available[h]
        ref = reference(available, data.ref)
        diff = outcomes - outcomes[np.arange(len(ref)), ref, None]
        error = np.sqrt(np.where(available, diff * diff, 0.0).sum(0)) / available.sum(0).clip(1)
        result.append({"quality": q.tolist(), "cost": c.tolist(), "uncertainty": error.tolist()})
    return result


@dataclass
class Estimate:
    prior: np.ndarray
    prices: np.ndarray
    scores: np.ndarray
    bills: np.ndarray
    uncertainty: np.ndarray
    allowed: np.ndarray

    @classmethod
    def predict(cls, learned, group, x, allowed):
        scored = x[0].astype(float)
        cost = x[1].astype(float)
        error = np.empty_like(scored)
        for j in np.unique(group):
            ix = np.flatnonzero(group == j)
            head = learned[j]
            p = x[:, ix]
            scored[ix] += np.einsum("k,knm->nm", head["quality"], signals(p, False))
            cost[ix] += np.einsum("k,knm->nm", head["cost"], signals(p, True))
            error[ix] = head["uncertainty"]
        valid = allowed & (x[19] > 0)
        valid[~valid.any(1)] = allowed[~valid.any(1)]
        if not valid.any(1).all():
            raise ValueError("Empty pool")
        # A small positive floor avoids routing to implausibly free expensive calls.
        return cls(x[0], x[1], scored, np.maximum(cost, 0.125 * x[1]), error, valid)


def design(x, style):
    # Region-centered scores, costs and their agreement across competing experts.
    prior, bill = x[:2].astype(float)
    active = x[19] > 0
    n = active.sum(1, keepdims=True).clip(1)
    qs = x[[2, 5, 7, 9, 11, 13, 15, 17]].astype(float)
    cs = x[[3, 6, 8, 10, 12, 14, 16, 18]].astype(float)
    dz = qs - prior
    dc = np.arcsinh(cs / bill.clip(1.0e-6)) - np.arcsinh(1.0)

    def average(a):
        return (a * active).sum(2) / n.T

    hard = np.column_stack([average(dz).T, average(dc).T, style])
    return np.column_stack(
        [
            hard,
            np.square(hard),
            dz[0],
            dc[0],
            dz.mean(0),
            dc.mean(0),
            dz.std(0),
            dc.std(0),
            dz[0] * dc[0],
        ]
    )


def fit_heads(d, style, g, x):
    base = fit_base(d, g, x)
    heads = []
    labels = np.unique(d.task)
    for j, name in enumerate(labels):
        ix = np.flatnonzero(g == j)
        a = design(x[:, ix], style[ix])
        mu = a.mean(0)
        sd = a.std(0).clip(0.01)
        a = ((a - mu) / sd).clip(-4.0, 4.0)
        ok = d.available[ix] & (x[19, ix] > 0)
        scale = (d.task == name).sum() * len(labels) * SIZE / (100 * len(d.task))
        # Learn differences relative to contemporaneous regional priors, using
        # only observations for available candidates. Costs stay in monetary units.
        y = relative(d.y[ix] - x[0, ix], ok)
        price = np.where(ok, d.cost[ix] * scale - x[1, ix], 0.0)
        targets = np.column_stack([y, price])
        # Effective rank is controlled relative to the empirical kernel trace.
        covariance = a.T @ a
        rhs = a.T @ targets
        trace = np.trace(covariance)
        # Quality is noisier than price. Fit the same design with stronger shrinkage.
        blocks = []
        for penalty, region in ((64, slice(None, y.shape[1])), (1, slice(y.shape[1], None))):
            system = covariance.copy()
            system.flat[:: len(system) + 1] += penalty * trace / len(ix) + 1.0e-6
            blocks.append(np.linalg.solve(system, rhs)[:, region])
        weights = np.column_stack(blocks)
        heads.append(dict(mean=mu.tolist(), scale=sd.tolist(), weights=weights.tolist()))
    return dict(base=base, heads=heads)


def predict_heads(learned, style, group, x, allowed):
    base = Estimate.predict(learned["base"], group, x, allowed)
    q, c = x[0].astype(float), x[1].astype(float)
    for j in np.unique(group):
        ix = np.flatnonzero(group == j)
        head = learned["heads"][j]
        a = design(x[:, ix], style[ix])
        b = ((a - head["mean"]) / head["scale"]).clip(-4.0, 4.0)
        u, v = np.split(b @ head["weights"], 2, axis=1)
        q[ix] += u
        c[ix] += v
    return base, q, np.maximum(0.125 * x[1], c)


def calibrator(d, style, record, rows):
    training = d.take(rows)
    models = fit_heads(training, style[rows], record["groups"], record["estimates"])
    valid = training.available[:, d.ref]
    ref_bill = np.where(valid, training.cost[:, d.ref], 0.0)
    groups = training.task
    scale = len(np.unique(groups)) * SIZE / (100 * len(rows))
    typical = float(np.median([ref_bill[groups == g].sum() * scale for g in np.unique(groups)]))
    return dict(heads=models, typical=typical)


def estimates(head, style, group, x, available, ref):
    """Use the same expected cost for both endpoints of the caution parameter."""
    base, quality, cost = predict_heads(head["heads"], style, group, x, available)
    q = base.prior + (0.5 * base.scores + 0.5 * quality - base.prior)
    c = 0.5 * base.bills + 0.5 * cost
    fine = x[13].astype(float)
    denom = np.where(base.allowed, fine, -np.inf).max(1).clip(1.0e-6)
    local = (fine[:, ref] / denom).clip(0.0, 1.0)[:, None] ** 2
    maturity = (head["typical"] / base.prices[:, ref, None].clip(1.0e-6)).clip(0.0, 1.0) ** 0.5
    spread = np.where(x[19] > 0, fine - base.prior, 0.0).std(1, keepdims=True)
    mix = spread / (spread + base.uncertainty.mean(1, keepdims=True) + 1.0e-6)
    correction = 0.5 * mix * (fine - q)
    neutral = q + correction
    cautious = q - 2.0 * base.uncertainty * local * maturity + correction
    return neutral, cautious, c, base.allowed
