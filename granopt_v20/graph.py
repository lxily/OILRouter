"""Implicit conflict graph and budgeted search over partially overlapping actions."""

from dataclasses import dataclass

import numpy as np

from granopt_v17.exchange import EPS
from granopt_v19.ledger import balance, gap
from granopt_v19.search import retain

from .market import BUY, CASH, COUNT, DOWNSIDE, MASS, OBSERVED, PREDICTED, QUALITY, TURN

# Vertices cover the full block or one side of either binary partition.
SCOPES = (15, 3, 12, 5, 10)


def cover(mask):
    return (np.asarray(mask)[..., None] & (1 << np.arange(4))) != 0


def move_count(levels, base):
    """Canonical independent-set size. A block is constant or split along a single axis."""
    a = levels.reshape(len(levels), -1, 4)
    b = base.reshape(-1, 4)
    same = (a == a[:, :, :1]).all(axis=2)
    ok = (a[:, :, :2] == a[:, :, 2:]).all(axis=2) | (
        (a[:, :, 0] == a[:, :, 1]) & (a[:, :, 2] == a[:, :, 3])
    )
    if not ok.all():
        raise ValueError("Overlapping threshold actions")
    diff = (a != b).sum(axis=2)
    return np.where(same, diff > 0, diff // 2).sum(axis=1)


def describe(levels, base):
    plan = []
    for g, (a, b) in enumerate(zip(levels.reshape(-1, 4), base.reshape(-1, 4), strict=True)):
        if (a == b).all():
            continue
        for level in np.unique(a[a != b]):
            mask = int((1 << np.flatnonzero(a == level)).sum())
            if mask not in SCOPES:
                raise ValueError("Incompatible masks")
            plan.append([g, mask, int(level)])
    return plan


def reconstruct(base, plan):
    out = base.copy().reshape(-1, 4)
    used = np.zeros(len(out), int)
    for g, mask, level in plan:
        if not (0 <= g < len(out)) or mask not in SCOPES or used[g] & mask:
            raise ValueError("Conflicting actions")
        out[g, cover(mask)] = level
        used[g] |= mask
    return out.ravel()


def exposure(total, n):
    return np.sqrt(np.maximum(0.0, n * total[..., DOWNSIDE]))


def allowed(total, market, limits, weighted):
    _, mass, cap = limits
    if weighted:
        return ((total[..., MASS] <= mass + EPS) & (exposure(total, market.n) <= cap + EPS)).all(
            axis=-1
        )
    return (total[..., COUNT] <= mass + EPS).all(axis=-1)


def feasible(total, regions, market, cfg, limits, weighted=True):
    score_loss = market.start[:, QUALITY] - total[..., QUALITY]
    return (
        (gap(total, regions, cfg["target_pct"] / 100, False) <= EPS)
        & (score_loss <= limits[0] + EPS).all(axis=-1)
        & allowed(total, market, limits, weighted)
    )


def utility(total, market, cfg, price, weighted=True):
    delta = total - market.start
    point = delta[..., QUALITY] + price * delta[..., PREDICTED]
    if weighted:
        point -= cfg["risk_penalty"] * np.sqrt(np.maximum(0.0, total[..., DOWNSIDE]))
    return balance(point)


def region_count(flows):
    # A region must be active in both training scenarios.
    return np.any(np.abs(flows.reshape(len(flows), -1, 2, 2)) > EPS, axis=2).sum(axis=1).min(axis=1)


def regional_flows(market, levels):
    return (
        market.values[market.coords, levels][:, :, :, CASH]
        .reshape(len(levels), -1, 4, 2)
        .sum(axis=2)
    )


@dataclass
class Graph:
    group: np.ndarray
    mask: np.ndarray
    level: np.ndarray
    delta: np.ndarray

    @classmethod
    def make(cls, market):
        vals = market.values.reshape(market.groups, 4, -1, 2, 9)
        a = market.base.reshape(-1, 4)[:, 0]
        diff = vals - vals[np.arange(len(a)), :, a][:, :, None, :, :]
        rows = []
        for g in range(market.groups):
            n = market.k if g % 2 == 0 else vals.shape[2]
            for m in SCOPES:
                d = diff[g, cover(m), :n].sum(axis=0)
                take = np.flatnonzero(d[:, :, COUNT].sum(axis=1) > EPS)
                if not len(take):
                    continue
                # Distinct scopes remain distinct even if training effects coincide.
                _, idx = np.unique(d[take].reshape(len(take), -1), axis=0, return_index=True)
                rows.extend((g, m, l, d[l]) for l in take[np.sort(idx)])
        if not rows:
            return cls(*(np.empty(0, int) for _ in range(3)), np.zeros((0, 2, 9)))
        group, mask, level, delta = zip(*rows, strict=True)
        return cls(np.asarray(group), np.asarray(mask), np.asarray(level), np.asarray(delta))

    def shortlist(self, market, cfg, limits, price, weighted, partial):
        trial = market.start + self.delta
        ok = allowed(trial, market, limits, weighted)
        if not partial:
            ok &= self.mask == 15
        possible = np.flatnonzero(ok)
        if len(possible) <= cfg["shortlist"]:
            return possible
        rank = utility(trial[ok], market, cfg, price, weighted)
        # Keep both directions and each scope in play, including net spenders.
        order = np.argsort(-rank, kind="stable")
        key = 16 * self.group[possible] + self.mask[possible]
        first = order[np.unique(key[order], return_index=True)[1]]
        cash = self.delta[ok, :, CASH].min(axis=1)
        take = retain(rank, cash, cfg["shortlist"])
        return possible[np.unique(np.r_[take, first])]


def optimize(market, graph, cfg, limits, price, weighted, partial):
    """Bounded beam for a budgeted independent set, retaining a feasible incumbent."""
    options = graph.shortlist(market, cfg, limits, price, weighted, partial)
    chosen = market.base.copy()
    used = np.zeros((1, market.groups), int)
    levels = chosen[None, :]
    total = market.start[None, :, :]
    flows = regional_flows(market, levels)
    best = (
        0.0 if feasible(total, region_count(flows), market, cfg, limits, weighted)[0] else -np.inf
    )
    target = cfg["target_pct"] / 100
    age = searched = 0
    for step in range(1, cfg["max_depth"] + 1):
        # A vertex conflicts with any previously occupied bit of its own block.
        p, j = np.nonzero((used[:, graph.group[options]] & graph.mask[options]) == 0)
        v = options[j]
        if len(v) == 0:
            break
        g = graph.group[v]
        t = total[p] + graph.delta[v]
        marginal = flows[p, g] + graph.delta[v, :, CASH]
        sign = 1.0 - 2.0 * (g % 2)
        valid = (marginal * sign[:, None] >= -EPS).all(axis=1)
        valid &= (t[..., CASH] >= target - cfg["bridge"] - EPS).all(axis=1)
        valid &= allowed(t, market, limits, weighted)
        if not valid.any():
            break
        searched = step
        p, v, g, t, marginal = (x[valid] for x in (p, v, g, t, marginal))
        idx = np.arange(len(p))
        occupied = used[p].copy()
        occupied[idx, g] |= graph.mask[v]
        revised = levels[p].copy().reshape(len(p), -1, 4)
        revised[idx, g] = np.where(cover(graph.mask[v]), graph.level[v, None], revised[idx, g])
        revised = revised.reshape(len(p), -1)
        regional = flows[p].copy()
        regional[idx, g] = marginal
        count = region_count(regional)
        ok = feasible(t, count, market, cfg, limits, weighted)
        value = utility(t, market, cfg, price, weighted)
        if np.any(ok):
            at = int(np.argmax(np.where(ok, value, -np.inf)))
            if value[at] > best + EPS:
                chosen, best = revised[at].copy(), float(value[at])
                age = 0
            else:
                age += 1
        else:
            age += 1
        if (np.isfinite(best) and age >= cfg["patience"]) or step == cfg["max_depth"]:
            break
        # Equivalent states can be reached through different orders.
        key = np.column_stack([revised, occupied]).astype(np.int16)
        packed = key.view(np.dtype((np.void, key.dtype.itemsize * key.shape[1]))).ravel()
        idx = np.sort(np.unique(packed, return_index=True)[1])
        penalty = 0.04 * gap(t, count, target, False)
        penalty += np.maximum(0.0, market.start[:, QUALITY] - t[..., QUALITY] - limits[0]).max(
            axis=1
        )
        choose = idx[
            retain((value - penalty)[idx], t[idx, :, CASH].min(axis=1) - target, cfg["width"])
        ]
        levels, used, total, flows = revised[choose], occupied[choose], t[choose], regional[choose]
    if not np.isfinite(best):
        return np.zeros_like(chosen), searched
    return chosen, searched


def record(market, levels, method, cfg, limits, price, steps=0, source="", parents=None):
    t = market.sum(levels)
    flow = regional_flows(market, levels[None])
    signs = 1.0 - 2.0 * (np.arange(market.groups) % 2)
    valid = bool(feasible(t, region_count(flow)[0], market, cfg, limits, method != "count"))
    actions = describe(levels, market.base)
    assert np.array_equal(reconstruct(market.base, actions), levels)
    ok = valid and bool(np.all(flow * signs[:, None] >= -EPS)) and len(actions) <= cfg["max_moves"]
    return {
        "variant": "market",
        "choices": levels.tolist(),
        "feasible": ok,
        "actions": actions,
        "edits": len(actions),
        "depth": len(actions),
        "searched": steps,
        "source": source,
        "parents": parents or [],
        "price": price,
        "target_pct": cfg["target_pct"],
        "released": (t[:, CASH] + t[:, BUY]).tolist(),
        "spent": t[:, BUY].tolist(),
        "gain": t[:, OBSERVED].tolist(),
        "expected": t[:, QUALITY].tolist(),
        "extra": t[:, COUNT].tolist(),
        "weighted": t[:, MASS].tolist(),
        "risk": exposure(t, market.n).tolist(),
        "turnover": t[:, TURN].tolist(),
        "partial": sum(m != 15 for _, m, _ in actions),
    }
