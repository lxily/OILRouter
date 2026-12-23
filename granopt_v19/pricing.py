"""Conditional calibration and economically priced upgrades for V17's fixed roles."""

from dataclasses import dataclass

import numpy as np

from granopt_v16.models import normalizer
from granopt_v17.offers import Offers, menus
from granopt_v17.prepare import config as previous


def offers(parts, groups, parent, controls, old, revised, available):
    cfg = {**previous()["search"], "variants": ["directed", "margin"]}
    return dict(menus(parts, groups, parent, controls, old, revised, available, cfg))


def edge_ids(raw, m):
    return (raw.block[None, :] // 2 * m + raw.table[0]) * m + raw.table


def observations(raw):
    """Use each distinct offered purchase once per query, even across repeated price levels."""
    source = raw.table[0]
    quote = (raw.block % 2 == 1)[None, :] & (raw.table != source)
    level, row = np.nonzero(quote)
    keys = np.column_stack([row, raw.table[level, row]])
    first = np.unique(keys, axis=0, return_index=True)[1]
    return level[first], row[first]


def estimate(raw, data, indices, prior):
    """Shrink residuals for each (predicted region, source model, target model)."""
    if prior <= 0:
        raise ValueError("Nonpositive prior")
    ix = np.asarray(indices, int)
    if not len(ix) or len(np.unique(ix)) != len(ix):
        raise ValueError("Invalid calibration split")
    m = data.available.shape[1]
    ids = edge_ids(raw, m)
    pos = np.full(len(raw.block), -1)
    pos[ix] = np.arange(len(ix))
    level, row = observations(raw)
    keep = pos[row] >= 0
    level, row = level[keep], row[keep]
    _, price = normalizer(data.take(ix))
    src, dst = raw.table[0, row], raw.table[level, row]
    value = raw.forecast[level, row]
    cash = -raw.saving[level, row]
    err = data.y[row, dst] - data.y[row, src] - value
    extra = price[pos[row], dst] - price[pos[row], src]
    # Relative costs are robust to regions with widely differing typical bills.
    deviation = np.clip((extra - cash) / (0.10 + cash), -2.0, 2.0)
    count = m * m * len(np.unique(data.task))
    cells = ids[level, row]

    def total(x):
        return np.bincount(cells, weights=x, minlength=count)

    n = total(np.ones(len(err)))
    correction = total(err) / (n + prior)
    variance = np.maximum(0.0, (total(err**2) + 0.14 * prior) / (n + prior) - correction**2)
    return np.stack(
        [correction, total(deviation) / (n + prior), np.sqrt(variance / (n + prior)), n], axis=1
    )


def crossfit(raw, data, fold, prior):
    """Each training prediction gets calibration from other folds in that scenario."""
    if len(fold) != len(raw.block) or len(np.unique(fold)) < 2:
        raise ValueError("Expected multiple calibration folds")
    m = data.available.shape[1]
    keys = edge_ids(raw, m)
    stats = np.zeros((*keys.shape, 4))
    for j in np.unique(fold):
        rows = fold == j
        stats[:, rows] = estimate(raw, data, np.flatnonzero(~rows), prior)[keys[:, rows]]
    return stats


@dataclass
class Repricing:
    raw: Offers
    quality: np.ndarray
    expense: np.ndarray
    error: np.ndarray

    @classmethod
    def make(cls, raw, stats):
        enabled = (raw.block % 2 == 1) & (raw.table != raw.table[0])
        adjustment, cost, se, _ = stats.transpose(2, 0, 1)
        trust = 0.55 * np.abs(raw.forecast) + 0.020
        gain = raw.forecast + np.clip(adjustment, -trust, trust)
        cash = -raw.saving
        price = cash + np.clip(cost * (cash + 0.10), -0.50 * cash, 0.50 * cash)
        return cls(
            raw,
            np.where(enabled, gain, raw.forecast),
            np.where(enabled, price, cash),
            np.where(enabled, se, 0.0),
        )

    def menu(self, variant, anchor, cfg):
        raw = self.raw
        if variant == "plain":
            return raw
        if variant not in ("safe", "value", "buy", "trim"):
            raise ValueError("Unknown upgrade variant")
        q = self.quality - (0.0 if variant == "value" else cfg["caution"]) * self.error
        c = self.expense
        src = raw.table[0]
        n = len(src)
        rows = np.arange(n)
        buy = raw.block % 2 == 1
        active = buy & (raw.table != src)
        if variant == "trim":
            levels = np.asarray(anchor)[raw.block]
            active &= levels[None, :] == np.arange(len(q))[:, None]
        bids = np.asarray(cfg["bids"])
        selected = []
        # The zero choice competes with all distinct original upgrade bids.
        for rate in bids:
            value = np.where(active, q - rate * c, -np.inf)
            level = value.argmax(axis=0)
            selected.append(np.where(value[level, rows] > 1e-12, level, 0))
        at = np.stack(selected)

        def extend(a):
            return np.vstack([a, a[at, rows]])

        return Offers(raw.block, extend(raw.table), extend(q), -extend(c))


def tables(sets, models, anchor, cfg, m):
    raw = sets["directed"]
    pricing = Repricing.make(raw, models[edge_ids(raw, m)])
    result = {k: (s.table, s.block) for k, s in sets.items()}
    for v in cfg["variants"]:
        s = pricing.menu(v, anchor, cfg)
        result[v] = (s.table, s.block)
    return result
