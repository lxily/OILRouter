"""Plan the model order and stop when the next call has insufficient value."""

from dataclasses import dataclass

import numpy as np

from .model.agreement import DISCOUNT


def inverse(cost, sample):
    """For an ordered gain sample solve mean(max(gain - cutoff, 0)) = cost."""
    gains = np.asarray(sample, float)[::-1]
    cost = np.asarray(cost, float)
    if (
        not len(gains)
        or (np.diff(gains) > 0).any()
        or not np.isfinite(gains).all()
        or not np.isfinite(cost).all()
        or (cost < 0).any()
    ):
        raise ValueError("Invalid reservation problem")
    n = len(gains)
    sums = gains.cumsum()
    count = np.arange(1, n + 1)
    breaks = (sums - count * gains) / n
    k = np.searchsorted(np.maximum.accumulate(breaks), cost, side="right").clip(1, n)
    return (sums[k - 1] - n * cost) / k


def reservations(prices, q, c, valid, groups, distributions):
    """Per-model reservation scores before the first call."""
    # The optional pure-cost endpoint is always last.
    mixed = len(prices) - int(prices[-1] is None)
    rates = np.asarray(prices[:mixed])
    n, m = q.shape
    if not valid.any(1).all() or not np.isfinite(c).all() or (c < 0).any():
        raise ValueError("Invalid pool or prices")
    value = np.full((len(prices), n, m), -np.inf)
    for g in np.unique(groups):
        i = np.flatnonzero(groups == g)
        for j, sample in enumerate(distributions[g]):
            paid = rates[:, None] * c[i, j]
            value[:mixed, i, j] = np.where(valid[i, j], q[i, j] + inverse(paid, sample), -np.inf)
    if prices[-1] is None:
        cheapest = np.where(valid, c, np.inf).argmin(1)
        value[-1, np.arange(n), cheapest] = 0.0
    return value


def reservation_order(prices, q, c, valid, groups, distributions, depth):
    """Static policies commit to an order and adapt only the stopping time."""
    if not 1 <= depth <= q.shape[1]:
        raise ValueError("Invalid depth")
    value = reservations(prices, q, c, valid, groups, distributions)
    ids = np.argsort(-value, axis=2, kind="stable")[:, :, :depth].astype(np.int16)
    thresholds = np.take_along_axis(value, ids, axis=2)
    return ids, thresholds


def single_path(prices, quality, costs, allowed):
    return np.stack(
        [
            np.where(allowed, -costs if p is None else quality - p * costs, -np.inf).argmax(1)
            for p in prices
        ]
    ).astype(np.int16)


@dataclass
class Plan:
    prior: np.ndarray
    order: np.ndarray
    limit: np.ndarray

    def row(self, i):
        return self.prior[i], self.order[:, i], self.limit[:, i]


def schedule(cfg, profile, neutral, cautious, cost, valid, group, samples, *, price_index=None):
    """Plan a single requested price online, or the full grid for training and export."""
    prices = cfg.rates if price_index is None else (cfg.rates[price_index],)
    prior = profile.prior(neutral, cautious)
    if profile.calls == 1 or prices == (None,):
        order = single_path(prices, prior, cost, valid)[:, :, None]
        return Plan(prior, order, np.zeros_like(order, dtype=float))
    order, limit = reservation_order(
        prices, prior, cost, valid, group, samples, min(profile.calls, cost.shape[1])
    )
    return Plan(prior, order, limit)


def validate_path(profile, plan, observed, links, fees):
    """Replay paid prefixes on the training fold for all prices and prompts."""
    ids, limits = plan.order, plan.limit
    rows = np.arange(len(fees))
    if profile.calls == 1:
        chosen = ids[:, :, 0]
        return chosen, fees[rows, chosen]

    shape = ids.shape[:2]
    chosen = np.full(shape, -1, np.int16)
    active = np.ones(shape, bool)
    best = np.full(shape, -np.inf)
    paid = np.zeros(shape)
    base = plan.prior + observed
    if profile.agreement:
        evidence = links * profile.agreement
        votes = np.zeros(ids.shape)
    for k in range(ids.shape[2]):
        active &= limits[:, :, k] > best
        if not active.any():
            break
        current = ids[:, :, k]
        paid += np.where(active, fees[rows, current], 0.0)
        if profile.agreement:
            for i in range(k):
                old = ids[:, :, i]
                votes[:, :, i] += evidence[rows, old, current]
                votes[:, :, k] += evidence[rows, current, old]
            pool = ids[:, :, : k + 1]
            scores = base[rows[:, None], pool] + votes[:, :, : k + 1] / max(1, k) ** DISCOUNT
            idx = scores.argmax(2)
            winner = np.take_along_axis(pool, idx[:, :, None], axis=2)[:, :, 0]
            value = scores.max(2)
            update = active
        else:
            winner = current
            value = base[rows, current]
            update = active & (value > best)
        chosen = np.where(update, winner, chosen)
        best = np.where(update, value, best)
    if (chosen < 0).any():
        raise ValueError("Empty paid prefix")
    return chosen, paid
