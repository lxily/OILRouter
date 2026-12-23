"""Feasibility repair, non-dominated parents, and regional crossover."""

import numpy as np

from granopt_v19.ledger import balance

from .graph import feasible, move_count, region_count, regional_flows, utility
from .market import PREDICTED


def nondominated(quality, saving):
    """Maximize both objectives. Keep one representative of identical objective pairs."""
    order = np.lexsort((-quality, -saving))
    best = np.maximum.accumulate(quality[order])
    return order[quality[order] > np.r_[-np.inf, best[:-1]]]


def unique(plans):
    flat = np.ascontiguousarray(plans)
    key = flat.view(np.dtype((np.void, flat.itemsize * flat.shape[1]))).ravel()
    return np.sort(np.unique(key, return_index=True)[1])


def valid(market, plans, cfg, limits):
    t = market.sum(plans)
    flows = regional_flows(market, plans)
    sign = 1.0 - 2.0 * (np.arange(market.groups) % 2)
    mask = feasible(t, region_count(flows), market, cfg, limits)
    mask &= (flows * sign[:, None] >= -1e-12).all(axis=(1, 2))
    mask &= move_count(plans, market.base) <= cfg["max_moves"]
    return mask, t


def revert(plans, base):
    """Release a whole disputed block, preserving graph independence."""
    if not len(plans):
        return plans
    rows, blocks = np.nonzero((plans != base).reshape(len(plans), -1, 4).any(axis=2))
    repair = plans[rows].copy().reshape(len(rows), len(base) // 4, 4)
    repair[np.arange(len(rows)), blocks] = base.reshape(-1, 4)[blocks]
    return repair.reshape(len(rows), len(base))


class Archive:
    def __init__(self, market, initial, cfg, limits):
        self.market, self.cfg, self.limits = market, cfg, limits
        self.plans = np.stack(list(initial.values()))
        self.names = list(initial)
        self.origin = [[] for _ in self.names]
        self.filter()

    def filter(self):
        ix = unique(self.plans)
        ok, t = valid(self.market, self.plans[ix], self.cfg, self.limits)
        use = ix[ok]
        if not len(use):
            raise ValueError("No funded initial policy")
        self.plans = self.plans[use]
        self.total = t[ok]
        self.names = [self.names[i] for i in use]
        self.origin = [self.origin[i] for i in use]

    def leaders(self):
        gain = utility(self.total, self.market, self.cfg, 0.0)
        cash = balance(self.total[..., PREDICTED] - self.market.start[:, PREDICTED])
        front = nondominated(gain, cash)
        if len(front) > self.cfg["elites"]:
            front = front[np.linspace(0, len(front) - 1, self.cfg["elites"], dtype=int)]
        return front

    def breed(self, rng, generation):
        top = self.leaders()
        if len(top) < 2:
            return 0
        # A whole release/purchase block is inherited from exactly one parent.
        n = self.cfg["offspring"]
        a = rng.integers(len(top), size=n)
        b = (a + rng.integers(1, len(top), size=n)) % len(top)
        x, y = top[a], top[b]
        gene = rng.random((n, self.market.groups)) < 0.5
        children = np.where(np.repeat(gene, 4, axis=1), self.plans[x], self.plans[y])
        pick = unique(children)
        children = children[pick]
        valid_rows, _ = valid(self.market, children, self.cfg, self.limits)
        ancestry = [[self.names[l], self.names[r]] for l, r in zip(x[pick], y[pick], strict=True)]
        failed = children[~valid_rows]
        repair = revert(failed, self.market.base)
        if len(repair):
            changed = (failed != self.market.base).reshape(len(failed), -1, 4).any(axis=2)
            ids = np.flatnonzero(~valid_rows)
            ancestry.extend([ancestry[ids[i]] for i in np.nonzero(changed)[0]])
        old = len(self.plans)
        self.plans = np.vstack([self.plans, children, repair])
        self.names.extend(f"cross{generation}.{i}" for i in range(len(children)))
        self.names.extend(f"repair{generation}.{i}" for i in range(len(repair)))
        self.origin.extend(ancestry)
        self.filter()
        return len(self.plans) - old

    def select(self, price):
        i = int(np.argmax(utility(self.total, self.market, self.cfg, price)))
        return self.plans[i], self.names[i], self.origin[i]

    def evolve(self, rng):
        for j in range(self.cfg["generations"]):
            if not self.breed(rng, j + 1):
                break
