"""Disjoint regional accounts and uncertainty of changing one policy into another."""

from dataclasses import dataclass

import numpy as np

from granopt.data import reference, task_weights
from granopt_v17.exchange import EPS, MIN_BUY, MIN_SHARE

CASH, SPEND, VALUE, FORECAST, ACTUAL, SWITCH, EXTRA = range(7)


def account(data, menu, anchor):
    n = len(data.task)
    rows = np.arange(n)
    w = task_weights(data.task)
    table = menu.table
    source = table[0]
    if not data.available[rows, table].all():
        raise ValueError("Ineligible change")
    price = data.cost[rows, source]
    bill = price.sum()
    ref = data.cost[rows, reference(data.available, data.ref)].sum()
    if min(ref, bill) <= 0:
        raise ValueError("Empty reference bill")
    saved = (price - data.cost[rows, table]) / bill
    gain = w * (data.y[rows, table] - data.y[rows, source])
    effects = np.zeros((len(anchor), len(table), 7))
    paired = np.zeros((len(anchor), len(table), len(table)))
    for g, a in enumerate(anchor):
        mask = menu.block == g
        y = gain[:, mask]
        money = saved[:, mask].sum(axis=1)
        # Predicted cost is normalized to GPT-5. Use that same unit for realized cash.
        expected = 0.7 * (menu.saving[:, mask] @ w[mask]) + 0.3 * money * bill / ref
        effects[g] = np.stack(
            [
                money,
                -(g % 2) * money,
                menu.forecast[:, mask] @ w[mask],
                expected,
                y.sum(axis=1),
                (table[:, mask] != source[mask]).sum(axis=1) / n,
                (table[:, mask] != table[a, mask]).sum(axis=1) / n,
            ],
            axis=1,
        )
        # This is a scale estimate, not a confidence guarantee. Add a small noise
        # floor when two actions differ yet have identical observed outcomes.
        gram = y @ y.T
        v = gram.diagonal()
        disagreement = table[:, None, mask] != table[None, :, mask]
        paired[g] = np.maximum(0.0, v[:, None] + v[None, :] - 2 * gram) + 0.01 * (
            disagreement @ (w[mask] ** 2)
        )
    return effects, paired


def gap(total, regions, target, free):
    net, spent = total[..., CASH], total[..., SPEND]
    need = np.maximum(0.0, target - net)
    if not free:
        release = spent + net
        need += np.maximum(0.0, np.maximum(MIN_BUY, MIN_SHARE * release) - spent)
    return need.max(axis=-1) + (regions < 2)


def balance(x):
    return 0.7 * x.mean(axis=-1) + 0.3 * x.min(axis=-1)


@dataclass
class Book:
    anchor: np.ndarray
    effects: np.ndarray
    variance: np.ndarray
    variant: str
    raw_count: int

    def __post_init__(self):
        d, k = self.effects.shape[:2]
        if self.anchor.shape != (d,) or d % 2 or self.effects.shape != (d, k, 2, 7):
            raise ValueError("Invalid account dimensions")
        if self.variance.shape != (d, k, k, 2) or not np.isfinite(self.effects).all():
            raise ValueError("Invalid paired uncertainty")
        self.index = np.arange(d)
        self.start = self.total(self.anchor)
        self.actions = self.allowed()

    def total(self, rules):
        return self.effects[self.index, rules].sum(axis=-3)

    def allowed(self):
        d, k = self.effects.shape[:2]
        actions = []
        for g in range(d):
            if g % 2 == 0 and self.variant in ("buy", "trim"):
                continue
            options = np.arange(k)
            if g % 2 == 0:
                options = options[: self.raw_count]
            elif self.variant == "trim":
                options = np.r_[0, options[self.raw_count :]]
            e = self.effects[g, options]
            # Signed roles must hold in both scenarios. The zero action is always legal.
            valid = (options == 0) | (((-1) ** g * e[..., CASH] > EPS).all(axis=1))
            valid &= (options != self.anchor[g]) & (e[..., EXTRA].sum(axis=1) > 0)
            pick = options[valid]
            if len(pick):
                keys = self.effects[g, pick].reshape(len(pick), -1)
                ids = np.unique(keys, axis=0, return_index=True)[1]
                actions.extend((g, l) for l in pick[np.sort(ids)])
        return np.asarray(actions, dtype=int).reshape(-1, 2)

    def uncertainty(self, a, b):
        return np.sqrt(self.variance[self.index, a, b].sum(axis=-2))


def build(sets, anchor, variant, raw_count):
    effects, variance = zip(*(account(d, m, anchor) for d, m in sets), strict=True)
    return Book(
        np.asarray(anchor),
        np.stack(effects, axis=2),
        np.stack(variance, axis=3),
        variant,
        raw_count,
    )
