"""Fit the model side of a match from training-fold outcomes and full call costs."""

import numpy as np

from ..config import Search
from ..data import task_weights
from ..model.feedback import Feedback
from ..model.matching import Matcher, opportunities
from ..policy import reservations
from ..search import search
from ..storage import SIZE
from .search import components

# A fixed tracing policy, independent of preferences and benchmark scores.
ANCHOR = Search(4, 0.5, 1, calibration=0.5, feedback=1, opening=0.625)
RATES = np.r_[0.0, np.exp2(np.arange(-6, 3))]


def traces(d, data, model, heads, scale, anchor, rates):
    """Compare forced starts on the same prompt. Also count actual additional calls."""
    n, m = d.y.shape
    count = np.zeros((n, m))
    costs = np.zeros((n, m))
    routes = np.zeros((len(rates), n, m, 7))
    for f, head in enumerate(heads):
        ix = np.flatnonzero(data["fold"] == f)
        batch, bank = components(data, ix)
        samples = model["distributions"][f]
        prior = anchor.prior(batch.neutral, batch.cautious)
        fees = head.prices(batch.group, batch.cost, anchor.calibration)
        costs[ix] = fees
        offer = reservations(rates * anchor.opening, prior, fees, batch.valid, batch.group, samples)
        first = offer.argmax(2)
        quality = np.zeros_like(offer)
        expense = np.zeros_like(offer)
        for j in range(m):
            # Only replay rows eligible for this candidate. Preserve the ordinary
            # search, including its stopping and answer-selection decisions.
            r = np.flatnonzero(batch.valid[:, j])
            if not len(r):
                continue
            rows = ix[r]
            b, e = components(data, rows)
            start = np.full((len(rates), len(rows)), j)
            plan = search(b, e, anchor, rates, samples, head, start=start)
            quality[:, r, j] = d.y[rows, plan.winner]
            expense[:, r, j] = plan.bills(d.cost[rows]) * scale[rows]
            actual = first[:, r] == j
            for later in plan.path[:, :, 1:].transpose(2, 0, 1):
                p, t = np.nonzero(actual & (later >= 0))
                np.add.at(count, (rows[t], later[p, t]), 1)
        for k, rate in enumerate(rates):
            rival, gap, dc, x = opportunities(offer[k], prior, fees, rate)
            ref = (np.arange(len(ix))[:, None], rival)
            # Learn residuals on separate quality and cost axes. The combined
            # reference prediction for quality minus rate times cost is gap.
            q = quality[k] - quality[k][ref]
            c = expense[k] - expense[k][ref]
            valid = batch.valid & (abs(gap) <= 0.2) & (rival != np.arange(m))
            routes[k, ix, :, :4] = x
            routes[k, ix, :, 4] = np.where(valid, q - gap - rate * dc, 0.0)
            routes[k, ix, :, 5] = np.where(valid, c - dc, 0.0)
            routes[k, ix, :, 6] = np.where(valid, 1 / (1 + (gap / 0.08) ** 2), 0.0)
    return routes, costs, count


def opportunity_fit(routes):
    """Ridge shrinkage per price, predicted region and model. Sparse cases revert to zero."""
    x = routes[..., :4]
    y = routes[..., 4:6]
    w = routes[..., 6, None]
    wx = (w * x).transpose(0, 2, 3, 1)
    lhs = wx @ x.transpose(0, 2, 1, 3) + np.diag([48.0, 128.0, 128.0, 128.0])
    rhs = wx @ y.transpose(0, 2, 1, 3)
    return np.linalg.solve(lhs, rhs)


def estimate(d, data, rows, head, scale, traced, anchor, rates):
    routes, fees, count = traced
    g, m = head.typical.shape
    paths = np.zeros((len(rates), g, m, 4, 2))
    value = np.zeros((g, m, 3, m))
    charge = np.zeros_like(value)
    ratio = np.ones((g, m))
    for region in range(g):
        ix = np.flatnonzero(rows & (data["group"] == region))
        if not len(ix):
            continue
        paths[:, region] = opportunity_fit(routes[:, ix])
        valid = data["valid"][ix] & d.available[ix]
        cost = np.where(valid, d.cost[ix] * scale[ix, None], 0.0)
        pred = np.where(valid, fees[ix], 0.0)
        # Estimate stage-specific prices with a prior of 32 typical paid calls.
        weights = count[ix] / len(rates)
        ref = np.maximum(pred.sum(0) / valid.sum(0).clip(1), 1e-8)
        ratio[region] = ((weights * cost).sum(0) + 32 * ref) / ((weights * pred).sum(0) + 32 * ref)
        price_residual = ((cost - pred) / ref).clip(-3, 5)
        obs = data["observed"][ix]
        score = anchor.prior(data["neutral"][ix], data["cautious"][ix]) + anchor.confidence * obs
        links = anchor.agreement * data["links"][ix]
        for j in range(m):
            active = valid[:, j]
            if not active.any():
                continue
            z = head.standardize(region, j, obs[:, j], data["text"][ix, j, 3])
            x = np.column_stack((np.ones(len(ix)), z))
            x[~active] = 0.0
            # When an already paid candidate j meets k, learn both successful
            # corrections and harmful replacements under the actual two-answer rule.
            better = score + links[:, :, j] > score[:, j, None] + links[:, j, :]
            realized = np.where(valid & active[:, None] & better, d.y[ix] - d.y[ix, j, None], 0.0)
            lhs = x.T @ x + np.diag([64.0, 128.0, 128.0])
            value[region, j] = np.linalg.solve(lhs, x.T @ realized)
            charge[region, j, 1:] = np.linalg.solve(
                lhs[1:, 1:] + 128 * np.eye(2), x[:, 1:].T @ price_residual
            )
            value[region, j, :, j] = 0.0
            charge[region, j, :, j] = 0.0
    return dict(
        rates=rates.tolist(),
        paths=paths.tolist(),
        value=value.tolist(),
        charge=charge.tolist(),
        ratio=ratio.tolist(),
    )


def fit(d, data, model, final, heads, *, anchor=ANCHOR, rates=RATES):
    scale = SIZE / len(d.task) / (100 * task_weights(d.task))
    traced = traces(d, data, model, heads, scale, anchor, rates)
    for f, head in enumerate(heads):
        params = estimate(d, data, data["fold"] != f, head, scale, traced, anchor, rates)
        head.matcher = Matcher.load(params)
    final["matcher"] = estimate(
        d, data, data["fold"] >= 0, Feedback.load(final), scale, traced, anchor, rates
    )
