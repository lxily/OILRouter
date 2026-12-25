"""Shared reservation plans and the two-objective selector."""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import uniform_filter1d

from granopt.data import task_weights
from granopt_v26.prepare import SIZE
from granopt_v35 import agree, reserve
from granopt_v35.core import single_path
from .fit import MODEL


@dataclass
class Plan:
    prior: np.ndarray
    order: np.ndarray
    limit: np.ndarray

    def row(self, i):
        return self.prior[i], self.order[:, i], self.limit[:, i]


def schedule(cfg, profile, neutral, cautious, cost, valid, group, samples):
    prior = profile.prior(neutral, cautious)
    if profile.calls == 1:
        order = single_path(cfg, prior, cost, valid)[:, :, None]
        return Plan(prior, order, np.zeros_like(order, dtype=float))
    order, limit = reserve.schedules(cfg, prior, cost, valid, group, samples,
                                    min(profile.calls, cost.shape[1]))
    return Plan(prior, order, limit)


def validate_path(profile, plan, observed, links, fees):
    """Vectorized replay of the same eligible prefix used in online routing."""
    if profile.calls == 1:
        ids = plan.order[:, :, 0]
        return ids, fees[np.arange(len(fees)), ids]
    trace = plan.order, plan.limit
    if profile.agreement:
        return agree.trace(MODEL, plan.prior, observed, trace, fees,
                           links * profile.agreement)[:2]
    ids, bill, _ = reserve.trace(plan.prior, observed, trace, fees, [plan.order.shape[2]])
    return ids[0], bill[0]


def frontier(quality, usd):
    """Minimize dollars and maximize macro accuracy, with stable exact ties."""
    quality, usd = np.asarray(quality, float), np.asarray(usd, float)
    if (quality.ndim != 1 or quality.shape != usd.shape or not len(usd) or (usd < 0).any()
            or not np.isfinite(quality).all() or not np.isfinite(usd).all()):
        raise ValueError("Invalid observations")
    order = np.lexsort((-quality, usd))
    previous = np.maximum.accumulate(np.r_[-np.inf, quality[order][:-1]])
    return order[quality[order] > previous]


def compromise(quality, usd, weight):
    """Minimize weighted worst regret in normalized quality and log expense."""
    keep = frontier(quality, usd)
    if len(keep) == 1:
        return int(keep[0])
    y = np.asarray(quality)[keep]
    c = np.log1p(np.asarray(usd)[keep])
    loss = np.maximum((1 - weight) * (y[-1] - y) / (y[-1] - y[0]),
                      weight * (c - c[0]) / (c[-1] - c[0]))
    return int(keep[loss.argmin()])


def alternatives(cfg):
    """Candidate local deviations. No shift can turn an endpoint into a mixed policy."""
    n = len(cfg.rates)
    base = list(cfg.profiles).index(cfg.spec["adaptive"]["anchor"])
    same = np.arange(n)
    yield base, same
    for p in range(len(cfg.profiles)):
        for delta in sorted({0, -cfg.shift, cfg.shift}):
            if p == base and not delta:
                continue
            k = same.copy()
            k[1:-1] = np.clip(k[1:-1] + delta, 1, n - 2)
            yield p, k


def adapt(cfg, d, group, fold, ids, bills, regions):
    """Shrink local price and depth changes toward an anchor via paired validation."""
    n, rows = ids.shape[1:]
    opts = cfg.spec["adaptive"]
    menu = list(alternatives(cfg))
    anchor = menu[0][0]
    price = np.asarray([*cfg.rates[:-1], 0.])[:, None]
    width = cfg.spec["grid"]["per_octave"] // 4
    weight = 100 * task_weights(d.task)
    choices = np.zeros((regions, n, 2), int)
    picked = np.full((n, rows), -1, np.int16)
    paid = np.zeros((n, rows))
    blocks = [-1, *np.unique(fold)]
    for g in range(regions):
        i = np.flatnonzero(group == g)
        initial = ids[anchor][:, i]
        cost = bills[anchor][:, i]
        scores = np.zeros((len(blocks), len(menu), n))
        for m, (p, k) in enumerate(menu[1:], 1):
            other = ids[p, k[:, None], i]
            gain = (d.y[i, other] - d.y[i, initial]) * weight[i]
            delta = (bills[p, k[:, None], i] - cost) * (SIZE / rows)
            paired = gain - price * delta
            paired[-1] = 0.
            # Smooth over nearby prices per prompt before estimating uncertainty.
            paired[1:-1] = uniform_filter1d(paired[1:-1], 2 * width + 1, axis=0, mode="nearest")
            for b, held in enumerate(blocks):
                a = paired[:, fold[i] != held]
                scores[b, m] = a.sum(1) - opts["uncertainty"] * np.linalg.norm(a, axis=1)
        for b, held in enumerate(blocks):
            winner = np.where(scores[b].max(0) > 1.e-10, scores[b].argmax(0), 0)
            p = np.array([m[0] for m in menu])[winner]
            k = np.stack([m[1] for m in menu])[winner, np.arange(n)]
            if held < 0:
                choices[g] = np.column_stack((p, k))
            else:
                test = i[fold[i] == held]
                pos = (p[:, None], k[:, None], test)
                picked[:, test], paid[:, test] = ids[pos], bills[pos]
    if (picked < 0).any():
        raise ValueError("Uncovered validation rows")
    return choices, picked, paid
