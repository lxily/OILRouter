"""Deterministic cost and quality frontier with a normalized regret preference."""

import numpy as np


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


def compromise(quality, usd, weight):
    """Minimize weighted worst regret in normalized quality and log expense."""
    if not 0 <= weight <= 1:
        raise ValueError("Cost preference must lie in [0, 1]")
    keep = frontier(quality, usd)
    if len(keep) == 1:
        return int(keep[0])
    y = np.asarray(quality)[keep]
    c = np.log1p(np.asarray(usd)[keep])
    loss = np.maximum(
        (1 - weight) * (y[-1] - y) / (y[-1] - y[0]), weight * (c - c[0]) / (c[-1] - c[0])
    )
    return int(keep[loss.argmin()])
