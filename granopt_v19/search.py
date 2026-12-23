"""Beam search from a funded V17 plan with paired marginal tests and optional reinvestment."""

from dataclasses import dataclass

import numpy as np

from granopt_v17.exchange import EPS, MIN_BUY, MIN_SHARE

from .ledger import ACTUAL, CASH, EXTRA, FORECAST, SPEND, SWITCH, VALUE, balance, gap


def utility(delta, price):
    return delta[..., VALUE] + price * delta[..., FORECAST]


@dataclass
class Candidate:
    ids: np.ndarray
    total: np.ndarray
    order: tuple
    merit: float
    violation: float


def better(x, y):
    if x.violation > EPS or y.violation > EPS:
        return x.violation + EPS < y.violation
    return x.merit > y.merit + EPS


class Stop:
    """Spend a bounded lookahead only while the incumbent gains enough to justify more edits."""

    def __init__(self, first, cfg, guarded=False):
        self.guarded = guarded
        self.best = first
        self.age = self.depth = self.accepted = 0
        self.live = True
        self.cfg = cfg

    def visit(self, new, book, price):
        if not self.live:
            return
        self.depth += 1
        old = self.best
        if better(new, old):
            delta = utility(new.total - old.total, price)
            error = book.uncertainty(new.ids, old.ids)
            advantage = balance(delta - self.cfg["penalty"] * error)
            # Guarded plans already bound the score loss and the number of changed
            # requests. Give a two-coordinate exchange a chance to close first.
            warm = self.guarded and self.depth <= 2
            if warm or old.violation > EPS or advantage > self.cfg["tolerance"]:
                self.best = new
                self.age = 0
                self.accepted += 1
                return
        self.age += 1
        if self.age >= self.cfg["patience"] and self.best.violation <= EPS:
            self.live = False


def retain(scores, net, width):
    """Keep policies at different funding levels, then fill the beam by surplus."""
    order = np.argsort(-scores, kind="stable")
    if len(order) <= width:
        return order
    band = np.searchsorted([-0.02, -0.005, 0.0, 0.005, 0.01, 0.02, 0.04, 0.08], net[order])
    leads = np.sort(np.unique(band, return_index=True)[1])
    other = np.ones(len(order), bool)
    other[leads] = False
    return np.r_[order[leads], order[other]][:width]


def layers(book, price, cfg, guarded=False):
    target = cfg["target_pct"] / 100
    g, l = book.actions.T
    start = book.anchor
    rules = start[None, :]
    totals = book.start[None, :, :]
    order = np.full((1, cfg["max_depth"]), -1, dtype=int)
    direction = book.effects[g, l] - book.effects[g, start[g]]
    for depth in range(1, cfg["max_depth"] + 1):
        parent, action = np.nonzero(rules[:, g] == start[g])
        sums = totals[parent] + direction[action]
        net = sums[..., CASH].min(axis=1)
        keep = net >= target - cfg["bridge"] - EPS
        if guarded:
            # The mass of queries differing from the start is monotone along a path.
            keep &= (sums[..., EXTRA] <= cfg["exposure"] + EPS).all(axis=1)
        if not keep.any():
            break
        parent, action, sums = parent[keep], action[keep], sums[keep]
        nxt = rules[parent].copy()
        nxt[np.arange(len(nxt)), g[action]] = l[action]
        # Every threshold can be revised only once. The state determines remaining moves.
        key = (
            np.ascontiguousarray(nxt).view(np.dtype((np.void, nxt.itemsize * nxt.shape[1]))).ravel()
        )
        pick = np.unique(key, return_index=True)[1]
        rules = nxt[pick]
        totals = sums[pick]
        order = order[parent[pick]].copy()
        order[:, depth - 1] = g[action[pick]]
        regions = rules.reshape(len(rules), -1, 2).any(axis=2).sum(axis=1)
        gain = balance(utility(totals - book.start, price))
        cash = totals[..., CASH].min(axis=1) - target
        violations = {free: gap(totals, regions, target, free) for free in (False, True)}
        if guarded:
            loss = book.start[:, VALUE] - totals[..., VALUE]
            over = np.maximum(0.0, loss.max(axis=1) - cfg["score_tolerance"])
            violations = {free: v + over for free, v in violations.items()}
        frontier = {}
        for free, v in violations.items():
            feasible = v <= EPS
            at = (
                int(np.argmax(np.where(feasible, gain, -np.inf)))
                if feasible.any()
                else int(v.argmin())
            )
            frontier[free] = Candidate(
                rules[at].copy(),
                totals[at].copy(),
                tuple(int(g) for g in order[at, :depth]),
                float(gain[at]),
                float(v[at]),
            )
        yield frontier
        # Shared search stream for the constrained and optional reinvestment comparisons.
        selected = [retain(gain - 0.05 * v, cash, cfg["width"]) for v in violations.values()]
        use = np.unique(np.concatenate(selected))
        rules, order, totals = rules[use], order[use], totals[use]


def record(book, item, stop, price, cfg, free, cap=None):
    total = book.total(item.ids)
    np.testing.assert_allclose(total, item.total, atol=1e-10)
    spend = total[:, SPEND]
    release = total[:, CASH] + spend
    return {
        "variant": book.variant,
        "choices": item.ids.tolist(),
        "target_pct": cfg["target_pct"],
        "feasible": bool(item.violation <= EPS),
        "edits": int(np.count_nonzero(item.ids)),
        "depth": len(item.order),
        "order": list(item.order),
        "searched": stop.depth if cap is None else cap,
        "accepted": stop.accepted if cap is None else None,
        "price": price,
        "optional": free,
        "merit": item.merit,
        "released": release.tolist(),
        "spent": spend.tolist(),
        "gain": total[:, ACTUAL].tolist(),
        "expected": total[:, VALUE].tolist(),
        "turnover": total[:, SWITCH].tolist(),
        "extra": total[:, EXTRA].tolist(),
        "uncertainty": book.uncertainty(item.ids, book.anchor).tolist(),
        "below_floor": bool((spend + EPS < np.maximum(MIN_BUY, MIN_SHARE * release)).any()),
    }


def sweep(book, price, cfg, ablate, guarded):
    if cfg["width"] < 1 or cfg["patience"] < 1 or price < 0 or cfg["max_depth"] < 1:
        raise ValueError("Invalid search parameters")
    target = cfg["target_pct"] / 100
    regions = np.count_nonzero(book.anchor.reshape(-1, 2).any(axis=1))
    first = {
        key: Candidate(
            book.anchor, book.start, (), 0.0, float(gap(book.start, regions, target, key))
        )
        for key in (False, True)
    }
    stop = {key: Stop(v, cfg, guarded) for key, v in first.items()}
    best = first.copy()
    out = {}
    fixed = (2, 4, 8)
    depth = 0
    for depth, frontier in enumerate(layers(book, price, cfg, guarded), 1):
        for free, item in frontier.items():
            stop[free].visit(item, book, price)
            if better(item, best[free]):
                best[free] = item
        if ablate and depth in fixed:
            out[f"cap{depth}"] = record(book, best[False], stop[False], price, cfg, False, depth)
        if not ablate and not any(t.live for t in stop.values()):
            break
    if ablate:
        for k in fixed:
            if f"cap{k}" not in out:
                out[f"cap{k}"] = record(book, best[False], stop[False], price, cfg, False, depth)
    for free, key in [
        (False, "guard" if guarded else "auto"),
        (True, "slack" if guarded else "free"),
    ]:
        out[key] = record(book, stop[free].best, stop[free], price, cfg, free)
    return out


def search(book, price, cfg, ablate=True):
    return {**sweep(book, price, cfg, ablate, False), **sweep(book, price, cfg, False, True)}
