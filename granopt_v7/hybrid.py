"""Memetic search over V6 sparse policies at an equal number of score evaluations."""

import numpy as np

from granopt.data import reference
from granopt_v6.bank import axes, decide, recipes
from granopt_v6.bank import config as base_config
from granopt_v6.evolution import METHODS as INITIAL_METHODS
from granopt_v6.evolution import (
    measure,
    price_stress,
    rank,
    result,
    sample,
    sparse_decode,
    trial_population,
    winners,
)

METHODS = ("random", "de", "hybrid", "guarded")


def neighborhood(parent, shape, n, rng):
    """One incumbent. Move shared coordinates, relocate exceptions, or trade two prices."""
    upper = np.asarray(shape) - [0, 1, 1]
    d = len(parent) - 1
    if d < 2:
        raise ValueError("Need at least two regions")
    p, b, c = np.rint(parent[0]).astype(int)
    prices = sparse_decode(parent[None], shape, 2)[0] // (shape[1] * shape[2])
    active = np.flatnonzero(prices != p)
    # Canonical encoding prevents unused priority genes from creating hidden edits.
    x = np.zeros((n, d + 1, 3))
    x[:, 0] = [p, b, c]
    x[:, 1:, 0] = prices
    x[:, 1 + active, 1:] = upper[1:]
    k = min(12, n)
    # Explore both directions in each ordered global coordinate.
    axis = np.arange(k) % 3
    shift = np.array([-1, 1, -2, 2])[np.arange(k) // 3]
    row = np.arange(k)
    x[row, 0, axis] = np.clip(x[row, 0, axis] + shift, 0, upper[axis])
    if n == k:
        return x
    # Half of the remaining moves replace one exception, the rest change a pair.
    row = np.arange(k, n)
    first = rng.integers(d, size=len(row))
    second = (first + rng.integers(1, d, size=len(row))) % d
    if len(active):
        use = np.arange(0, len(row), 3)
        first[use] = rng.choice(active, len(use))
        second[use] = (first[use] + rng.integers(1, d, size=len(use))) % d
    # Retain at most one old exception in the one-region moves.
    x[row, 1:, 1:] = 0
    single = (n - k) // 2
    if len(active):
        retain = np.where(first[:single] == active[0], active[-1], active[0])
        x[row[:single], 1 + retain, 1:] = upper[1:]
    deltas = rng.choice([-4, -3, -2, -1, 1, 2, 3, 4], size=len(row))
    x[row, 1 + first, 0] = np.clip(prices[first] + deltas, 0, upper[0])
    x[row, 1 + first, 1:] = upper[1:]
    both = row[single:]
    other = second[single:]
    x[both, 1 + other, 0] = np.clip(
        prices[other] - np.sign(deltas[single:]) * rng.integers(1, 5, len(both)), 0, upper[0]
    )
    x[both, 1 + other, 1:] = upper[1:]
    return x


def worst_fold(bank, ids):
    return bank.fold_gain[np.arange(len(bank.gain)), ids].sum(axis=-2).min(axis=-1)


def local_eligible(parent_worst, trial_worst, floor):
    """A local step cannot enlarge the worst fold's shortfall."""
    return trial_worst >= min(parent_worst, floor) - 1e-12


def solve(bank, seed, pp, cfg, base=None, shape=None, methods=METHODS, *, blocked=None):
    base = base or base_config()
    shape = shape or tuple(map(len, axes()))
    n, d = base["population"], len(bank.gain)
    upper = np.asarray(shape) - [0, 1, 1]
    cycles, depth = cfg["cycles"], cfg["local_batches"]
    if (
        base["exceptions"] != 2
        or n < 4
        or cycles < 1
        or depth < 0
        or base["generations"] % cycles
        or base["generations"] // cycles < depth
        or not set(methods) <= set(METHODS)
    ):
        raise ValueError("Invalid budget or encoding")
    level = base["floors_pp"].index(pp)
    target = pp / 100
    scalar = np.repeat(np.arange(bank.gain.shape[1])[:, None], d, axis=1)
    if len(scalar) != np.prod(shape) + 1:
        raise ValueError("Rule count mismatch")
    shared = measure(bank, scalar, base["protection"])
    downside = price_stress(bank, shape)
    if blocked is not None:
        if blocked.gain.shape != bank.gain.shape:
            raise ValueError("Incompatible topic scenarios")
        other_downside = price_stress(blocked, shape)
    order = rank(shared, target)
    x = sample(np.random.default_rng([seed, level, 710]), n, d, upper)
    x[0] = upper
    elite = order[order < np.prod(shape)][: min(n // 4, 12)]
    x[1 : len(elite) + 1] = np.column_stack(np.unravel_index(elite, shape))[:, None, :]
    start = np.concatenate((x[:, :1], x), axis=1)

    def assess(genome):
        ids = sparse_decode(genome, shape, 2)
        e = measure(bank, ids, base["protection"])
        e.adjusted += downside[np.arange(d), ids].sum(axis=1)
        if blocked is not None:
            # Same policy and nominal cost objective, two separate accuracy constraints.
            other = measure(blocked, ids, base["protection"])
            other.adjusted += other_downside[np.arange(d), ids].sum(axis=1)
            e.adjusted = np.minimum(e.adjusted, other.adjusted)
        return e, ids

    output = {}
    for method in methods:
        x = start.copy()
        kind = "random" if method == "random" else "de"
        rng = np.random.default_rng([seed, level, INITIAL_METHODS.index(kind), 418])
        local_rng = np.random.default_rng([seed, level, 717])
        current, ids = assess(x)
        evaluations = n
        accepted = 0
        rejected = 0
        local_steps = depth if method in ("hybrid", "guarded") else 0
        for _ in range(cycles):
            for _ in range(base["generations"] // cycles - local_steps):
                trial = trial_population(kind, x, current, target, upper, rng)
                e, rules = assess(trial)
                evaluations += len(trial)
                win = winners(current, e, target)
                x[win] = trial[win]
                ids[win] = rules[win]
                for k in ("cost", "gain", "adjusted"):
                    getattr(current, k)[win] = getattr(e, k)[win]
            for _ in range(local_steps):
                best = rank(current, target)[0]
                trial = neighborhood(x[best], shape, n, local_rng)
                e, rules = assess(trial)
                evaluations += len(trial)
                # Compare all local neighbors against the same incumbent.
                incumbent = type(e)(
                    *(getattr(current, k)[best] for k in ("cost", "gain", "adjusted"))
                )
                improve = winners(incumbent, e, target)
                if method == "guarded":
                    okay = local_eligible(
                        worst_fold(bank, ids[best]), worst_fold(bank, rules), target
                    )
                    if blocked is not None:
                        okay &= local_eligible(
                            worst_fold(blocked, ids[best]), worst_fold(blocked, rules), target
                        )
                    rejected += int((improve & ~okay).sum())
                    improve &= okay
                if improve.any():
                    order = rank(e, target)
                    idx = order[improve[order]][0]
                    x[best] = trial[idx]
                    ids[best] = rules[idx]
                    for k in ("cost", "gain", "adjusted"):
                        getattr(current, k)[best] = getattr(e, k)[idx]
                    accepted += 1
        at = rank(current, target)[0]
        output[method] = {
            **result(current, ids, at, target),
            "evaluations": evaluations,
            "accepted": accepted,
            "rejected": rejected,
            "local_evaluations": n * cycles * local_steps,
        }
    return output


def predict(parts, available, groups, choices, ref, menu=None):
    if menu is None:
        menu = recipes()
    ids = np.asarray(choices)[groups]
    if ids.min() < 0 or ids.max() > len(menu):
        raise ValueError("Invalid policy")
    p, r, h = menu[np.minimum(ids, len(menu) - 1)].T
    selected = decide(parts, available, p[:, None], r[:, None], h[:, None])
    return np.where(ids == len(menu), reference(available, ref), selected)
