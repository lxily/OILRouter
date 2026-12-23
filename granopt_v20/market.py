"""Common deployment actions and training-only downside estimates for V20."""

from dataclasses import dataclass

import numpy as np

from granopt.data import reference, task_weights
from granopt_v17.offers import apply_policy
from granopt_v19.pricing import tables as previous_tables
from granopt_v19.study import config as previous

CASH, BUY, QUALITY, PREDICTED, OBSERVED, COUNT, MASS, DOWNSIDE, TURN = range(9)


def strata(raw):
    """Cross two observable properties. No statistics over the inference batch."""
    switches = raw.table != raw.table[0]
    early = np.any(switches[1:9], axis=0)
    high = np.max(np.abs(raw.saving), axis=0) >= 0.60
    return 4 * raw.block + early.astype(int) + 2 * high.astype(int)


def union(sets, k):
    raw = sets["plain"]
    # Retain a single copy of the shared V17 levels, including level zero.
    return np.vstack([raw[0], *(sets[v][0][k:] for v in ("value", "safe", "trim"))])


def lift(rule, k, n):
    """Translate an existing whole-region policy without changing its choices."""
    v = rule["variant"]
    if v not in ("directed", "plain", "value", "safe", "buy", "trim"):
        raise ValueError("Unknown parent action family")
    offset = {"safe": n, "buy": n, "trim": 2 * n}.get(v, 0)
    ids = np.asarray(rule["choices"])
    return np.repeat(ids + np.where(ids >= k, offset, 0), 4).astype(np.int16)


def tables(sets, models, anchor, cfg, m):
    result = previous_tables(sets, models, anchor, previous()["search"], m)
    raw = sets["directed"]
    result["market"] = (union(result, len(raw.table)), strata(raw))
    return result


def downrisk(data, groups, fold, src, prior):
    """Estimate E[(score(source)-score(destination))_+^2] using other folds."""
    if prior <= 0 or len(np.unique(fold)) < 2:
        raise ValueError("Invalid calibration input")
    n, m = data.y.shape
    out = np.zeros((n, m))
    for g in np.unique(groups):
        rows = np.flatnonzero(groups == g)
        y = np.where(data.available[rows], data.y[rows], 0.0)
        pairs = data.available[rows, :, None] & data.available[rows, None, :]
        loss = np.maximum(0.0, y[:, :, None] - y[:, None, :]) ** 2
        for j in np.unique(fold[rows]):
            use = fold[rows] != j
            target = rows[~use]
            valid = pairs[use]
            costs = (loss[use] * valid).sum(axis=0)
            support = valid.sum(axis=0)
            rate = (costs + prior * 0.10) / (support + prior)
            np.fill_diagonal(rate, 0.0)
            out[target] = rate[src[target]]
    return out


@dataclass
class Market:
    base: np.ndarray
    values: np.ndarray
    n: int
    k: int

    def __post_init__(self):
        if (
            len(self.base) % 8
            or self.values.shape[0] != len(self.base)
            or self.values.shape[2:] != (2, 9)
            or not np.isfinite(self.values).all()
        ):
            raise ValueError("Invalid market dimensions")
        self.coords = np.arange(len(self.base))
        self.groups = len(self.base) // 4
        self.start = self.sum(self.base)

    def sum(self, levels):
        if levels.shape[-1] != len(self.base) or np.any(
            (levels < 0) | (levels >= self.values.shape[1])
        ):
            raise ValueError("Illegal price level")
        return self.values[self.coords, levels].sum(axis=-3)


def scenario(data, quote, anchor, fold, cfg):
    raw = quote.raw
    grid = previous()["search"]
    k = len(raw.table)
    levels = {
        v: (quote.menu(v, anchor, grid).table, None) for v in ("plain", "value", "safe", "trim")
    }
    table = union(levels, k)
    cell = strata(raw)
    n, m = data.y.shape
    rows = np.arange(n)
    src = apply_policy(raw.table, raw.block, anchor)
    if not data.available[rows, table].all():
        raise ValueError("Unavailable candidate")
    w = task_weights(data.task)
    baseline = table[0]
    bill = data.cost[rows, baseline].sum()
    ref = data.cost[rows, reference(data.available, data.ref)].sum()
    if min(bill, ref) <= 0:
        raise ValueError("Invalid training bill")
    risk = downrisk(data, raw.block // 2, fold, src, cfg["risk_prior"])

    # Restore the same score and price estimate for identical actions from different menus.
    def broadcast(values):
        matrix = np.zeros((n, m))
        matrix[rows, raw.table] = values
        return matrix[rows, table]

    mix = cfg["mix"]
    prediction = broadcast((1 - mix) * raw.forecast + mix * quote.quality)
    expense = broadcast((1 - mix) * raw.saving - mix * quote.expense)
    model_saving = data.cost[rows, baseline] - data.cost[rows, table]
    observed = data.y[rows, table] - data.y[rows, baseline]
    change = table != src
    values = np.zeros((4 * len(anchor), len(table), 9))
    parts = [
        model_saving / bill,
        (cell % 8 >= 4) * (-model_saving / bill),
        w * prediction,
        0.7 * w * expense + 0.3 * model_saving / ref,
        w * observed,
        change / n,
        w * change,
        (w**2) * risk[rows, table] * change,
        (table != baseline) / n,
    ]
    for j, col in enumerate(parts):
        for level, arr in enumerate(col):
            values[:, level, j] = np.bincount(cell, weights=arr, minlength=len(values))
    return values


def build(sets, anchor, folds, cfg):
    vals = [scenario(d, q, anchor, f, cfg) for (d, q), f in zip(sets, folds, strict=True)]
    return Market(
        np.repeat(anchor, 4).astype(np.int16),
        np.stack(vals, axis=2),
        len(sets[0][0].task),
        len(sets[0][1].raw.table),
    )
