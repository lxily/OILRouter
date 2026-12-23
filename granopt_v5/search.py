"""Multi-choice partitions. A root can stay intact or use two to four intervals."""

from dataclasses import dataclass
from itertools import product

import numpy as np

from granopt.data import task_weights
from granopt.predictors import actions


def outcomes(train):
    # All comparisons are paired with the reference on the exact same examples.
    a = actions(train.available, train.ref)
    score = np.take_along_axis(train.y, a, axis=1)
    dollars = np.take_along_axis(train.cost, a, axis=1)
    delta = (score - score[:, train.ref, None]) * task_weights(train.task)[:, None]
    refcost = float(dollars[:, train.ref].sum())
    if refcost <= 0:
        raise ValueError("Need a positive reference bill")
    return delta, dollars / refcost


def estimates(delta, cost):
    """Contribution to macro gain and the per-leaf radius of a box uncertainty set."""
    n = len(delta)
    gain = delta.sum(axis=0)
    radius = np.sqrt(n / (n - 1) * ((delta - gain / n) ** 2).sum(axis=0)) if n > 1 else np.abs(gain)
    return gain, radius, cost.sum(axis=0)


def branches(z, min_leaf):
    # One candidate for each useful cut. Replaying a threshold never uses row numbers.
    yield 0, [], np.zeros(len(z), dtype=np.intp)
    if len(z) < min_leaf * 2:
        return
    for col in range(z.shape[1]):
        u = z[:, col]
        q = np.unique(np.quantile(u, [0.25, 0.5, 0.75]))
        for cuts in [[v] for v in q] + [np.quantile(u, [1 / 3, 2 / 3]), q]:
            if len(cuts) < 1 or (len(cuts) == 1 and not isinstance(cuts, list)):
                continue
            group = np.searchsorted(cuts, u, side="right")
            if np.bincount(group, minlength=len(cuts) + 1).min() >= min_leaf:
                yield col, list(map(float, cuts)), group


@dataclass
class Menu:
    # Each plan identifies disjoint leaves. Root ranges index the plans by leaf count.
    gain: np.ndarray
    radius: np.ndarray
    cost: np.ndarray
    rules: list
    roots: list
    starts: np.ndarray


def make_menu(groups, count, signals, stats, cfg, ref):
    delta, cost = stats
    roots, rules, leaves, starts = [], [], [], []
    for g in range(count):
        indices = np.flatnonzero(groups == g)
        by_size = [[] for _ in range(4)]
        for axis, cuts, assignment in branches(signals[indices], cfg["min_leaf"]):
            by_size[len(cuts)].append(len(rules))
            starts.append(len(leaves))
            rules.append((axis, cuts))
            for side in range(len(cuts) + 1):
                ids = indices[assignment == side]
                if len(ids):
                    leaves.append(estimates(delta[ids], cost[ids]))
                else:
                    # An unused predicted class must have a defined reference action at runtime.
                    prior = np.full(delta.shape[1], -np.inf)
                    prior[ref] = 0
                    leaves.append((prior, np.zeros_like(prior), np.zeros_like(prior)))
        roots.append(by_size)
    return Menu(*(np.stack(v) for v in zip(*leaves)), rules, roots, np.asarray(starts))


def repair(values, ids, budget):
    """Optimal repair for a subset under a shared cap on the number of additional leaves."""
    # State at b represents at most b units. Unspent allocations are permitted.
    dp = np.zeros(budget + 1)
    back = []
    for i in ids:
        scores = np.full((min(budget + 1, values.shape[1]), budget + 1), -np.inf)
        for j in range(len(scores)):
            scores[j, j:] = dp[: budget + 1 - j] + values[i, j]
        back.append(scores.argmax(axis=0))
        dp = scores.max(axis=0)
    remaining = budget
    chosen = []
    for state in reversed(back):
        j = int(state[remaining])
        chosen.append(j)
        remaining -= j
    return np.asarray(chosen[::-1], dtype=int)


def total(scores, solution):
    return float(scores[np.arange(len(scores)), solution].sum())


def alns(values, initial, budget, iterations, rng):
    """Destroy and repair sets of roots, retaining the best feasible incumbent."""
    n = len(values)
    solution = initial.copy()
    best = total(values, solution)
    weights = np.ones(3)
    attempts = [0] * 3
    wins = [0] * 3
    # Operators vary root selection. A full DP is only used afterwards as a bound.
    potential = values.max(axis=1) - values[:, 0]
    for _ in range(iterations):
        op = int(rng.choice(3, p=weights / weights.sum()))
        attempts[op] += 1
        if op == 0:
            prob = np.ones(n)
        elif op == 1:
            prob = potential + 1e-7
        else:
            # Free slots from existing subdivisions, then try to redistribute them.
            prob = 1.0 + 3 * solution
        size = min(n, int(rng.integers(2, 6)))
        ids = np.sort(rng.choice(n, size, replace=False, p=prob / prob.sum()))
        free = budget - int(solution.sum()) + int(solution[ids].sum())
        change = repair(values, ids, free)
        diff = float((values[ids, change] - values[ids, solution[ids]]).sum())
        improved = diff > 1e-12
        if improved:
            solution[ids] = change
            best += diff
            wins[op] += 1
        weights[op] = 0.85 * weights[op] + 0.15 * (4 if improved else 1)
    upper = total(values, repair(values, range(n), budget))
    if solution.sum() > budget or best > upper + 1e-9:
        raise ArithmeticError("Invalid LNS certificate")
    return solution, {
        "operator_uses": attempts,
        "operator_wins": wins,
        "gap": max(0, upper - best),
        "repair_gain": best - total(values, initial),
    }


def pack(menu, sizes, plan_id, models):
    rules = []
    for root, extra in enumerate(sizes):
        p = int(plan_id[root, extra])
        col, cuts = menu.rules[p]
        offset = int(menu.starts[p])
        rules.append([col, cuts, models[offset : offset + extra + 1].tolist()])
    return rules


def catalog(menu, cfg, seed):
    """Generate Lagrangian support points and explicit deployable partition rules."""
    n = len(menu.roots)
    cap = cfg["extra_leaves"]
    for beta, price in product([0.0, *cfg["risks"]], cfg["prices"]):
        utility = menu.gain - beta * menu.radius - price * menu.cost
        # Stable tie-breaking by cost also handles the pure quality endpoint.
        best = utility.max(axis=1, keepdims=True)
        models = np.where(utility == best, menu.cost, np.inf).argmin(axis=1)
        score = np.add.reduceat(best.ravel(), menu.starts)
        values = np.full((n, 4), -np.inf)
        plan_id = np.full((n, 4), -1, int)
        for i, root in enumerate(menu.roots):
            for j, indices in enumerate(root):
                if indices:
                    p = indices[score[indices].argmax()]
                    values[i, j] = score[p]
                    plan_id[i, j] = p
        fixed = np.zeros(n, dtype=int)
        yield ("V2" if beta else "control"), beta, price, pack(menu, fixed, plan_id, models), {}
        binary = repair(values[:, :2], range(n), cap)
        if not beta:
            full = repair(values, range(n), cap)
            yield "V3", beta, price, pack(menu, full, plan_id, models), {}
        else:
            yield "V4-start", beta, price, pack(menu, binary, plan_id, models), {}
            rng = np.random.default_rng([seed, round(beta * 10000), round(price * 1e6)])
            sol, logs = alns(values, binary, cap, cfg["iterations"], rng)
            yield "V4", beta, price, pack(menu, sol, plan_id, models), logs


def apply(groups, z, rules):
    result = np.full(len(groups), -1, dtype=np.intp)
    for root, (col, cuts, models) in enumerate(rules):
        rows = np.flatnonzero(groups == root)
        intervals = np.searchsorted(cuts, z[rows, col], side="right")
        result[rows] = np.asarray(models)[intervals]
    if (result < 0).any():
        raise ValueError("Uncovered root")
    return result
