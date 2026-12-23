"""Sparse differential evolution with coordinated tabu moves and a shared archive."""

import numpy as np

from .exchange import EPS, Ledger, sparse_neighborhood


def evolve(ledger, starters, cfg, rng, target):
    pop = cfg["population"]
    width = ledger.d
    depth = cfg["max_blocks"]
    if not 2 <= depth <= width or pop < 4:
        raise ValueError("Invalid sparsity or population")

    def decode(x):
        levels = np.clip(np.rint(x[:, :width]), 0, ledger.k - 1).astype(np.int16)
        ranking = x[:, width:]
        allowed = np.argsort(-ranking, axis=1, kind="stable")[:, :depth]
        keep = np.zeros_like(levels)
        np.put_along_axis(keep, allowed, 1, axis=1)
        return ledger.project(levels * keep)

    x = rng.random((pop, 2 * width))
    x[:, :width] *= ledger.k - 1
    initial = starters[: min(pop // 2, len(starters))]
    n = len(initial)
    x[:n, :width] = initial
    x[:n, width:] = 0.4 * x[:n, width:] + 0.6 * (initial > 0)
    current = decode(x)
    merit = ledger.assess(current).merit(target)
    history = [current.copy()]
    scale = np.r_[np.full(width, ledger.k - 1), np.ones(width)]
    for _ in range(cfg["generations"]):
        # Distinct r1, r2 and r3, all different from the vector being replaced.
        random = rng.random((pop, pop))
        np.fill_diagonal(random, 2.0)
        a, b, c = np.argsort(random, axis=1)[:, :3].T
        mutant = x[a] + rng.uniform(0.45, 0.92, size=(pop, 1)) * (x[b] - x[c])
        mask = rng.random(x.shape) < 0.65
        mask[np.arange(pop), rng.integers(0, x.shape[1], size=pop)] = True
        trial = np.clip(np.where(mask, mutant, x), 0.0, scale)
        candidate = decode(trial)
        quality = ledger.assess(candidate).merit(target)
        accept = quality >= merit
        x[accept] = trial[accept]
        current[accept] = candidate[accept]
        merit[accept] = quality[accept]
        history.append(candidate)
    return current[merit.argmax()].copy(), history


def moves(current, ledger, depth, rng):
    """All one-coordinate moves, funded two-coordinate exchanges and relocations."""
    d, k = ledger.d, ledger.k
    single = np.tile(current, (d * k, 1))
    single[np.arange(d * k), np.repeat(np.arange(d), k)] = np.tile(np.arange(k), d)
    # Explore a less expensive source and a more expensive destination together.
    g = np.arange(0, d, 2)
    a, b = np.meshgrid(g, g + 1, indexing="ij")
    a, b = np.repeat(a.ravel(), 3), np.repeat(b.ravel(), 3)
    both = np.tile(current, (len(a), 1))
    rows = np.arange(len(a))
    for columns in (a, b):
        original = current[columns]
        step = rng.integers(1, 4, len(a))
        levels = np.where(
            rows % 3 == 0,
            original + step,
            np.where(rows % 3 == 1, original - step, rng.integers(1, k, len(a))),
        )
        both[rows, columns] = np.clip(levels, 0, k - 1)
    active = np.flatnonzero(current)
    off = np.flatnonzero(current == 0)
    src, dst = np.repeat(active, len(off)), np.tile(off, len(active))
    move = np.tile(current, (len(src), 1))
    move[np.arange(len(src)), src] = 0
    move[np.arange(len(src)), dst] = current[src]
    result = ledger.project(np.vstack([single, both, move]))
    change = (result != current).any(axis=1)
    return result[change & (np.count_nonzero(result, axis=1) <= depth)]


def tabu(start, ledger, target, cfg, rng):
    current = start.copy()
    best = ledger.assess(current[None]).merit(target)[0]
    forbid = np.zeros((ledger.d, ledger.k), int)
    history = []
    escapes = 0
    for step in range(cfg["tabu_steps"]):
        candidates = moves(current, ledger, cfg["max_blocks"], rng)
        if not len(candidates):
            break
        history.append(candidates)
        score = ledger.assess(candidates).merit(target)
        banned = ((forbid[ledger.coords, candidates] > step) & (candidates != current)).any(axis=1)
        # Aspiration allows a tabu reversal only for a new record.
        allow = ~banned | (score > best + EPS)
        if not allow.any():
            break
        i = np.where(allow, score, -np.inf).argmax()
        changed = np.flatnonzero(candidates[i] != current)
        forbid[changed, current[changed]] = step + 1 + int(rng.integers(3, 6))
        current = candidates[i]
        escapes += int(score[i] < best - EPS)
        best = max(best, score[i])
    return history, escapes


def optimize(a, b, cfg, seed):
    ledger = Ledger(a, b)
    short = sparse_neighborhood(ledger)
    pools = short["pool"]
    swap = short["swap"]
    depth = cfg["max_blocks"]
    result = {}
    for pct in cfg["savings_pct"]:
        target = pct / 100
        for method, points in short.items():
            two = method != "single"
            best = points.merit(target, two).argmax()
            result[f"{method}-{pct}"] = points.record(best, target, two)
        order = np.argsort(-swap.merit(target), kind="stable")
        starts = swap.rules[order[: cfg["population"]]]
        from_pool = pools.rules[(pools.size() <= depth)]
        if len(from_pool):
            top = ledger.assess(from_pool).merit(target).argmax()
            starts = np.vstack([starts[0], from_pool[top], starts[1:]])
        rng = np.random.default_rng([seed, pct, 1701])
        elite, archive = evolve(ledger, starts, cfg, rng, target)
        de = ledger.assess(elite[None])
        result[f"de-{pct}"] = de.record(0, target)
        local, escapes = tabu(elite, ledger, target, cfg, np.random.default_rng([seed, pct, 1711]))
        union = ledger.assess(np.vstack([starts, *archive, *local]))
        for method in ("chain", "forecast", "reserve"):
            score = union.merit(target, model_only=method == "forecast")
            if method == "reserve":
                # Discount improvements that depend on forecast bill errors or concentration.
                risk = exposure(ledger, union.rules)
                score = np.where(score > -10, score - 0.025 * risk, score)
            best = score.argmax()
            result[f"{method}-{pct}"] = {
                **union.record(best, target),
                "visited": len(union.rules),
                "escapes": escapes,
            }
    return result


def exposure(ledger, rules):
    index = ledger.coords, rules
    risk = np.zeros(len(rules))
    for bank in ledger.cases:
        measured = bank.saving[index]
        forecast = bank.predicted_saving[index]
        mismatch = np.abs(measured - forecast).sum(axis=1)
        concentration = np.abs(measured).max(axis=1)
        risk = np.maximum(risk, mismatch + 0.45 * concentration)
    return risk
