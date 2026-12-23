"""Multiple-choice quality-constrained policy selection, independent of the encoder."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import eye, kron, vstack

from .data import task_weights

EPS = 1e-10


@dataclass
class Instance:
    quality: np.ndarray
    cost: np.ndarray
    allowed: np.ndarray
    ref: int

    def __post_init__(self):
        if (
            self.quality.shape != self.cost.shape
            or self.allowed.shape != self.cost.shape
            or self.cost.ndim != 2
            or not self.allowed.any(axis=1).all()
            or not self.allowed[:, self.ref].all()
        ):
            raise ValueError("Invalid strategy matrix")
        if not (np.isfinite(self.cost).all() and np.isfinite(self.quality).all()):
            raise ValueError("Non-finite strategy metrics")

    @property
    def baseline(self):
        return float(self.quality[:, self.ref].sum())

    def totals(self, choices):
        ix = (np.arange(len(self.cost)), choices)
        if not self.allowed[ix].all():
            raise ValueError("Disallowed strategy")
        return float(self.quality[ix].sum()), float(self.cost[ix].sum())

    def best_quality(self):
        top = np.where(self.allowed, self.quality, -np.inf).max(axis=1)
        return np.where(self.allowed & (self.quality == top[:, None]), self.cost, np.inf).argmin(
            axis=1
        )

    def save(self, path):
        np.savez(path, quality=self.quality, cost=self.cost, allowed=self.allowed, ref=self.ref)

    @classmethod
    def load(cls, path):
        with np.load(path) as d:
            return cls(d["quality"], d["cost"], d["allowed"], int(d["ref"]))


def build_instance(train, clusters, actions, k):
    """Use realized training outcomes for the policy's actual choice, including fallback."""
    if not np.take_along_axis(train.available, actions, axis=1).all():
        raise ValueError("Unobserved outcome selected")
    score = np.take_along_axis(train.y, actions, axis=1)
    cost = np.take_along_axis(train.cost, actions, axis=1)
    p = np.zeros((k, actions.shape[1]))
    c = np.zeros_like(p)
    np.add.at(p, clusters, score * task_weights(train.task)[:, None])
    np.add.at(c, clusters, cost)
    allowed = np.ones_like(p, dtype=bool)
    empty = np.bincount(clusters, minlength=k) == 0
    allowed[empty] = False
    allowed[empty, train.ref] = True
    return Instance(p, c, allowed, train.ref)


@dataclass
class Solution:
    choices: np.ndarray | None
    status: str
    elapsed: float
    steps: int
    lower_bound: float | None = None
    gap: float | None = None


def exact(instance, floor, seconds=60):
    start = perf_counter()
    k, m = instance.cost.shape
    if instance.totals(instance.best_quality())[0] < floor - EPS:
        return Solution(None, "infeasible", perf_counter() - start, 0)
    # A dominated alternative cannot improve either objective.
    p, c, ok = instance.quality, instance.cost, instance.allowed
    better = (p[:, :, None] >= p[:, None, :]) & (c[:, :, None] <= c[:, None, :])
    strict = (
        (p[:, :, None] > p[:, None, :])
        | (c[:, :, None] < c[:, None, :])
        | (np.arange(m)[:, None] < np.arange(m))
    )
    keep = ok & ~(better & strict & ok[:, :, None]).any(axis=1)
    # Scaling avoids losing small per-task contributions to solver tolerances.
    mat = vstack([kron(eye(k), np.ones((1, m))), (p * 1e5).reshape(1, -1)], format="csc")
    con = LinearConstraint(mat, np.r_[np.ones(k), floor * 1e5], np.r_[np.ones(k), np.inf])
    r = milp(
        c.ravel(),
        integrality=1,
        bounds=Bounds(0, keep.ravel().astype(float)),
        constraints=con,
        options={"time_limit": seconds, "mip_rel_gap": 0.0},
    )
    elapsed = perf_counter() - start
    if r.status not in (0, 1):
        raise RuntimeError(f"Unexpected MILP result on feasible instance: {r.message}")
    choices = None if r.x is None else r.x.reshape(k, m).argmax(axis=1)
    if choices is not None:
        q, cost = instance.totals(choices)
        if q < floor - EPS or abs(cost - r.fun) > 1e-6:
            raise ValueError("MILP returned an invalid assignment")

    def finite(value):
        return float(value) if value is not None and np.isfinite(value) else None

    return Solution(
        choices,
        "optimal" if r.status == 0 else "limit",
        elapsed,
        int(r.mip_node_count or 0),
        finite(r.mip_dual_bound),
        finite(r.mip_gap),
    )


def best_pair(dq, dc, valid, slack):
    """Best feasible two-cluster reassignment via a sweep over sorted quality deltas.

    As the first move's gain grows, the set of feasible second moves expands.
    Keep its two cheapest entries from distinct clusters to exclude self-pairs.
    """
    m = dq.shape[1]
    flat = np.flatnonzero(valid)
    gain, price = dq.ravel(), dc.ravel()
    order = flat[np.argsort(gain[flat], kind="stable")].tolist()
    pos = len(order) - 1
    first = second = None
    result, best = None, -EPS
    for i in order:
        while pos >= 0 and gain[order[pos]] + gain[i] + slack >= -EPS:
            j = order[pos]
            pos -= 1
            if first is None or price[j] < price[first]:
                if first is not None and first // m != j // m:
                    second = first
                first = j
            elif first // m != j // m and (second is None or price[j] < price[second]):
                second = j
        other = first if first is not None and first // m != i // m else second
        if other is not None and price[i] + price[other] < best:
            best = price[i] + price[other]
            result = [divmod(i, m), divmod(other, m)]
    return result


def neighborhood(instance, s, slack, level):
    k, m = instance.cost.shape
    current = (np.arange(k), s)
    dq = instance.quality - instance.quality[current][:, None]
    dc = instance.cost - instance.cost[current][:, None]
    if level == 1:
        value = np.where(instance.allowed & (dq + slack >= -EPS), dc, np.inf)
        row, col = np.unravel_index(value.argmin(), value.shape)
        return [(row, col)] if value[row, col] < -EPS else None
    if level == 2:
        a, b = np.triu_indices(k, 1)
        i, j = (a, s[b]), (b, s[a])
        valid = instance.allowed[i] & instance.allowed[j] & (dq[i] + dq[j] + slack >= -EPS)
        values = np.where(valid, dc[i] + dc[j], np.inf)
        if values.size and values.min() < -EPS:
            t = values.argmin()
            return [(a[t], s[b[t]]), (b[t], s[a[t]])]
        return None
    if level != 3:
        raise ValueError("Unknown neighborhood")
    return best_pair(dq, dc, instance.allowed & (np.arange(m) != s[:, None]), slack)


def vnd(instance, floor, seconds=60):
    start = perf_counter()
    s = instance.best_quality()
    quality, _ = instance.totals(s)
    if quality < floor - EPS:
        return Solution(None, "infeasible", perf_counter() - start, 0)
    level, steps = 1, 0
    while level <= 3 and perf_counter() - start < seconds:
        change = neighborhood(instance, s, quality - floor, level)
        if change is None:
            level += 1
            continue
        for i, new in change:
            quality += instance.quality[i, new] - instance.quality[i, s[i]]
            s[i] = new
        level = 1
        steps += 1
    if instance.totals(s)[0] < floor - EPS:
        raise ArithmeticError("Infeasible final VND solution")
    return Solution(s, "local" if level > 3 else "limit", perf_counter() - start, steps)


SOLVERS = {"milp": exact, "vnd": vnd}
