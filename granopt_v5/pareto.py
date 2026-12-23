"""Discrete Pareto dynamic programming and training-only target selection."""

import numpy as np


def skyline(cost, gain):
    # Sort gain descending on ties so equal costs leave at most one point.
    order = np.lexsort((-gain, cost))
    g = gain[order]
    return order[np.r_[True, g[1:] > np.maximum.accumulate(g[:-1])]]


def pareto_dp(options, cap):
    """Exact non-dominated set for the supplied local choices and leaf budget.

    One row per option contains normalized cost, conservative gain and additional leaves.
    For each exact budget keep labels (cost, gain, path) in increasing cost order.
    """
    states = {0: (np.zeros(1), np.zeros(1), np.empty((1, 0), int))}
    for option in options:
        candidates = {}
        for used, (c, q, paths) in states.items():
            for j, (dc, dq, leaves) in enumerate(option):
                k = used + int(leaves)
                if k <= cap and np.isfinite(dq):
                    candidates.setdefault(k, []).append((c + dc, q + dq, paths, j))
        states = {}
        for k, batch in candidates.items():
            c = np.concatenate([b[0] for b in batch])
            q = np.concatenate([b[1] for b in batch])
            keep = skyline(c, q)
            old = np.concatenate([b[2] for b in batch])
            col = np.repeat([b[3] for b in batch], [len(b[0]) for b in batch])
            states[k] = c[keep], q[keep], np.column_stack((old[keep], col[keep]))
    c, q, paths = (np.concatenate(seq) for seq in zip(*states.values()))
    keep = skyline(c, q)
    return c[keep], q[keep], paths[keep]


def combinations(menu, policies, cfg):
    # Build a deterministic per-root library of fixed actions and local V3/V4 designs.
    # Combining the roots of distinct policies can yield unsupported Pareto points.
    families = {"V3", "V4", "V4-start"}
    local = []
    for i, root in enumerate(menu.roots):
        slots = {
            (menu.rules[p][0], tuple(menu.rules[p][1])): menu.starts[p] for ids in root for p in ids
        }
        bank = {(0, (), (m,)): None for m in range(menu.gain.shape[1])}
        for tag, rules in policies.items():
            if tag.split("/")[0] in families:
                dim, cuts, models = rules[i]
                if len(set(models)) > 1:
                    bank[dim, tuple(cuts), tuple(models)] = None
        table = []
        for dim, cuts, models in bank:
            ix = slots[dim, cuts] + np.arange(len(models)), np.asarray(models)
            table.append(
                (menu.cost[ix].sum(), menu.gain[ix].sum(), menu.radius[ix].sum(), len(cuts))
            )
        local.append((list(bank), np.array(table)))
    for risk in cfg["risks"]:
        opts = []
        for _, table in local:
            c, g, s, h = table.T
            opts.append(np.column_stack((c, g - risk * s, h)))
        cost, gain, paths = pareto_dp(opts, cfg["extra_leaves"])

        def decode(row, local=local):
            return [
                [col, list(cuts), list(ids)]
                for (bank, _), j in zip(local, row, strict=True)
                for col, cuts, ids in [bank[j]]
            ]

        # If a bound cannot be reached, use the closest endpoint and record that fact.
        for budget in cfg["budgets"]:
            idx = int(np.searchsorted(cost, budget, side="right")) - 1
            yield (
                "V5-B",
                risk,
                budget,
                decode(paths[max(idx, 0)]),
                {"label_count": len(cost), "clipped": idx < 0},
            )
        for floor in cfg["gain_floors_pp"]:
            idx = int(np.searchsorted(gain, floor / 100))
            yield (
                "V5-Q",
                risk,
                floor,
                decode(paths[min(idx, len(cost) - 1)]),
                {"label_count": len(cost), "clipped": idx == len(cost)},
            )


def frontier(scores):
    # Deterministic tie breaking, favoring simpler stored partitions.
    keys = sorted(
        scores,
        key=lambda tag: (
            scores[tag]["total"],
            -scores[tag]["accuracy"],
            sum(r["extra"] for r in scores[tag]["logs"]),
            tag,
        ),
    )
    answer = []
    for key in keys:
        if not answer or scores[key]["accuracy"] > scores[answer[-1]]["accuracy"] + 1e-12:
            answer.append(key)
    return answer


def select(scores, cfg):
    front = frontier(scores)
    out = {"quality": front[-1]}
    for pp in cfg["targets_pp"]:
        name = "balanced" if pp == 0 else f"{'plus' if pp > 0 else 'minus'}-{abs(pp):g}pp"
        out[name] = next((k for k in front if scores[k]["delta"] >= pp / 100 - 1e-12), front[-1])
    return out
