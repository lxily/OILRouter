"""Constrained evolution in a product of ordered recipe grids. No arithmetic on model IDs."""

from dataclasses import dataclass

import numpy as np

from .bank import axes

METHODS = ("random", "ga", "de")


def lower_tail(values, mass=0.25):
    """Average of the smallest mass of an equal-weight discrete distribution."""
    if not 0 < mass <= 1:
        raise ValueError("Invalid tail mass")
    n = values.shape[-1]
    w = np.clip(mass * n - np.arange(n), 0, 1) / (mass * n)
    return np.sort(values, axis=-1) @ w


@dataclass
class Evaluation:
    cost: np.ndarray
    gain: np.ndarray
    adjusted: np.ndarray


def measure(bank, choices, protection):
    """Paired gain, penalized by root-sum-square uncertainty and weak-fold shortfall."""
    groups = np.arange(bank.gain.shape[0])
    ix = (groups, choices)
    cost = bank.cost[ix].sum(axis=-1)
    gain = bank.gain[ix].sum(axis=-1)
    radius = np.sqrt(bank.variance[ix].sum(axis=-1))
    by_fold = bank.fold_gain[ix].sum(axis=-2)
    stress = np.maximum(0, gain - lower_tail(by_fold))
    return Evaluation(cost, gain, gain - protection * (0.75 * radius + 0.25 * stress))


def rank(metrics, threshold):
    # Two-stage order. Feasible beats infeasible, then cost or remaining violation.
    shortfall = np.maximum(0, threshold - metrics.adjusted - 1e-12)
    return np.lexsort((-metrics.adjusted, metrics.cost, shortfall), axis=-1)


def winners(parent, trial, floor):
    a = np.maximum(0, floor - parent.adjusted - 1e-12)
    b = np.maximum(0, floor - trial.adjusted - 1e-12)
    cheaper = trial.cost < parent.cost
    tie = (trial.cost == parent.cost) & (trial.adjusted > parent.adjusted)
    return (b < a) | ((a == b) & (cheaper | tie))


def decode(genome, shape):
    # Coordinates are ranks on increasing grids. The extra price slot means reference.
    index = np.rint(genome).astype(int)
    p, b, h = np.moveaxis(index, -1, 0)
    return np.where(p == shape[0], np.prod(shape), (p * shape[1] + b) * shape[2] + h)


def sparse_decode(x, shape, exceptions):
    """First block sets a common rule. Up to k ranked regions can override price alone."""
    base = np.broadcast_to(x[:, :1], x[:, 1:].shape).copy()
    limit = min(exceptions, base.shape[1])
    priority = x[:, 1:, 1]
    ids = np.argsort(-priority, axis=1, kind="stable")[:, :limit]
    row = np.arange(len(x))[:, None]
    # The third coordinate activates a particular exception.
    active = x[row, 1 + ids, 2] >= (shape[2] - 1) / 2
    base[row, ids, 0] = np.where(active, x[row, 1 + ids, 0], base[row, ids, 0])
    return decode(base, shape)


def price_stress(bank, shape):
    """Local downside when a price moves by one grid slot. Reference is invariant."""
    q = bank.gain[:, :-1].reshape((len(bank.gain), *shape))
    padded = np.pad(q, ((0, 0), (1, 1), (0, 0), (0, 0)), mode="edge")
    low = (padded[:, 2:] + padded[:, :-2] - 2 * q) * 0.25
    out = np.zeros_like(bank.gain)
    out[:, :-1] = np.minimum(low, 0).reshape(len(q), -1)
    return out


def uniform(rng, n, dims, upper):
    return rng.integers(upper + 1, size=(n, dims, 3)).astype(float)


def sample(rng, n, dims, upper):
    # Include nearby variants of shared rules as well as free block combinations.
    shared = uniform(rng, n, 1, upper)
    free = uniform(rng, n, dims, upper)
    change = rng.random((n, dims, 1)) < rng.random((n, 1, 1))
    return np.where(change, free, shared)


def trial_population(method, x, metrics, floor, upper, rng):
    n, d, _ = x.shape
    if method == "random":
        return sample(rng, n, d, upper)
    if method == "de":
        # DE/rand/1/bin. Select distinct donors without the target.
        noise = rng.random((n, n))
        np.fill_diagonal(noise, 2.0)
        a, b, c = np.argpartition(noise, 2, axis=1)[:, :3].T
        mutant = x[a] + rng.uniform(0.4, 0.95, (n, 1, 1)) * (x[b] - x[c])
        mutant = upper - np.abs(np.mod(mutant, 2 * upper) - upper)
        mask = rng.random(x.shape) < 0.55
        mask.reshape(n, -1)[np.arange(n), rng.integers(3 * d, size=n)] = True
        return np.where(mask, mutant, x)
    if method != "ga":
        raise ValueError("Unknown search operator")
    order = rank(metrics, floor)
    # Tournament selection, uniform crossover on complete routing rules, block mutation.
    a, b = order[rng.integers(n, size=(2, n, 3)).min(axis=-1)]
    child = np.where(rng.random((n, d, 1)) < 0.5, x[a], x[b])
    return np.where(rng.random((n, d, 1)) < 1 / d, uniform(rng, n, d, upper), child)


def front(m):
    order = np.lexsort((-m.adjusted, m.cost))
    q = m.adjusted[order]
    return order[np.r_[True, q[1:] > np.maximum.accumulate(q[:-1]) + 1e-12]]


def result(m, choices, i, floor):
    return {
        "choices": choices[i].tolist(),
        "cost_ratio": float(m.cost[i]),
        "gain": float(m.gain[i]),
        "adjusted": float(m.adjusted[i]),
        "feasible": bool(m.adjusted[i] >= floor - 1e-12),
    }


def search(bank, cfg, seed, shape=None, *, control_levels=()):
    shape = shape or tuple(map(len, axes()))
    n, d = cfg["population"], len(bank.gain)
    upper = np.asarray(shape) - [0, 1, 1]
    if n < 4 or np.any(upper <= 0) or np.prod(shape) + 1 != bank.gain.shape[1]:
        raise ValueError("Population or bank shape mismatch")
    scalar = np.repeat(np.arange(bank.gain.shape[1])[:, None], d, axis=1)
    kappa = cfg["protection"]
    shared = measure(bank, scalar, kappa)
    downside = price_stress(bank, shape)
    output = {}
    diagnostics = {}
    methods = (*METHODS, "sparse", "stable")
    if control_levels:
        methods += ("stable-random", "stable-noguard")
    for level, pp in enumerate(cfg["floors_pp"]):
        if control_levels and pp not in control_levels:
            continue
        target = pp / 100
        name = f"{pp:g}"
        order = rank(shared, target)
        output[f"shared/{name}"] = result(shared, scalar, order[0], target)
        init = np.random.default_rng([seed, level, 710])
        x0 = sample(init, n, d, upper)
        # Identical starting populations. Keep a reference and strong shared incumbents.
        x0[0] = upper
        elite = order[order < np.prod(shape)][: min(n // 4, 12)]
        x0[1 : len(elite) + 1] = np.column_stack(np.unravel_index(elite, shape))[:, None, :]
        sparse0 = np.concatenate((x0[:, :1], x0), axis=1)
        for method in methods:
            limited = method not in METHODS
            operator = method if not limited else ("random" if method == "stable-random" else "de")
            rng = np.random.default_rng([seed, level, METHODS.index(operator), 418])
            x = (sparse0 if limited else x0).copy()

            def rules(points, limited=limited):
                return (
                    sparse_decode(points, shape, cfg["exceptions"])
                    if limited
                    else decode(points, shape)
                )

            def assess(points, method=method, rules=rules):
                ids = rules(points)
                e = measure(bank, ids, 0 if method == "stable-noguard" else kappa)
                if method.startswith("stable"):
                    e.adjusted += downside[np.arange(d), ids].sum(axis=1)
                return e

            current = assess(x)
            for _ in range(cfg["generations"]):
                trial = trial_population(operator, x, current, target, upper, rng)
                res = assess(trial)
                win = winners(current, res, target)
                x[win] = trial[win]
                for k in ("cost", "gain", "adjusted"):
                    getattr(current, k)[win] = getattr(res, k)[win]
            at = rank(current, target)[0]
            output[f"{method}/{name}"] = result(current, rules(x), at, target)
            diagnostics[f"{method}/{name}"] = {
                "distinct": len(np.unique(rules(x), axis=0)),
                "evaluations": n * (cfg["generations"] + 1),
            }
    # Matched controls are diagnostics only and cannot enter the deployment portfolio.
    if control_levels:
        return output, diagnostics
    # Recombine the constrained champions along the cost/gain frontier.
    starts = np.asarray(
        [r["choices"] for key, r in output.items() if not key.startswith("random/")]
    )
    pool = np.unique(np.vstack([starts, scalar]), axis=0)
    for _ in range(cfg["exchange_rounds"]):
        m = measure(bank, pool, kappa)
        keep = front(m)
        base = pool[keep]
        # Each pair of Pareto policies can exchange any complete region rule.
        swaps = []
        for g in range(d):
            donors = np.unique(base[:, g])
            children = np.repeat(base, len(donors), axis=0)
            children[:, g] = np.tile(donors, len(base))
            swaps.append(children)
        pool = np.unique(np.vstack([base, *swaps]), axis=0)
    scores = measure(bank, pool, kappa)
    for pp in cfg["floors_pp"]:
        target = pp / 100
        idx = rank(scores, target)[0]
        output[f"exchange/{pp:g}"] = result(scores, pool, idx, target)
    for line, values in (("quality", scores.gain), ("guarded-quality", scores.adjusted)):
        output[line] = result(scores, pool, np.lexsort((scores.cost, -values))[0], -1)
    diagnostics["front_size"] = len(front(scores))
    return output, diagnostics
