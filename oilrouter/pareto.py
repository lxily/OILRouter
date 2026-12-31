"""Training-only preferences for the cost frontier and reference-relative savings."""

import numpy as np

from .config import preference


def least_cost(gap, error, usd, uncertainty):
    """Minimize expense subject to a paired, task-balanced training margin."""
    gap, error, usd = (np.asarray(v, float) for v in (gap, error, usd))
    if (
        gap.ndim != 1
        or gap.shape != error.shape
        or gap.shape != usd.shape
        or not np.isfinite([gap, error, usd]).all()
        or (error < 0).any()
        or (usd < 0).any()
        or not 0 <= uncertainty <= 5
    ):
        raise ValueError("Invalid parity estimates")
    lower = gap - uncertainty * error
    valid = np.flatnonzero(lower >= 0)
    if not len(valid):
        raise ValueError("No setting meets the requested training margin")
    order = np.lexsort((-gap[valid], -lower[valid], usd[valid]))
    return int(valid[order[0]])


def training_choices(cfg, validation):
    """Resolve both types of preference from the same ordered training records."""
    names = list(cfg.points)

    def metric(key):
        return [validation[name][key] for name in names]

    usd = metric("usd")
    chosen = select_preferences(cfg, metric("accuracy"), usd, cfg.spec["preferences"])
    if margins := cfg.spec.get("parity"):
        gap, error = metric("gap"), metric("se")
        for name, strength in margins.items():
            chosen[name] = least_cost(gap, error, usd, strength)
    return {name: names[j] for name, j in chosen.items()}


def select_preferences(cfg, quality, usd, preferences):
    """Choose on the entire frontier or a specified subset using only training results."""
    matched = {k for k, p in cfg.search.items() if p.matching}
    mask = np.array([key.split("@")[0] in matched for key in cfg.points])
    quality, usd = np.asarray(quality), np.asarray(usd)
    control = quality[~mask], usd[~mask]
    result = {}
    for name, spec in preferences.items():
        weight, scope = preference(spec)
        ix = np.arange(len(mask)) if scope is None else np.flatnonzero(mask == scope)
        # Hold the origin and scales fixed when toggling the matching module.
        chosen = compromise(quality[ix], usd[ix], weight, reference=control if scope else None)
        result[name] = int(ix[chosen])
    return result


def frontier(quality, usd):
    """Minimize dollars and maximize macro accuracy, with stable exact ties."""
    quality, usd = np.asarray(quality, float), np.asarray(usd, float)
    if (
        quality.ndim != 1
        or quality.shape != usd.shape
        or not len(usd)
        or (usd < 0).any()
        or not np.isfinite(quality).all()
        or not np.isfinite(usd).all()
    ):
        raise ValueError("Invalid observations")
    order = np.lexsort((-quality, usd))
    previous = np.maximum.accumulate(np.r_[-np.inf, quality[order][:-1]])
    return order[quality[order] > previous]


def compromise(quality, usd, weight, *, reference=None):
    """Minimize weighted worst regret in normalized quality and log expense."""
    if not 0 <= weight <= 1:
        raise ValueError("Cost preference must lie in [0, 1]")
    keep = frontier(quality, usd)
    if len(keep) == 1:
        return int(keep[0])
    y = np.asarray(quality)[keep]
    c = np.log1p(np.asarray(usd)[keep])
    yr, cr = y, c
    if reference is not None:
        r = frontier(*reference)
        if len(r) > 1:
            yr = np.asarray(reference[0])[r]
            cr = np.log1p(np.asarray(reference[1])[r])
    loss = np.maximum(
        (1 - weight) * (yr[-1] - y) / (yr[-1] - yr[0]), weight * (c - cr[0]) / (cr[-1] - cr[0])
    )
    return int(keep[loss.argmin()])
