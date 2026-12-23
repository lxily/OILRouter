"""Per-prompt alternative model selections. This module never consumes outcomes."""

import numpy as np

from granopt_v6.bank import recipes
from granopt_v7.hybrid import predict

FAMILIES = ("price", "factor", "pair", "joint", "guard", "cost")


def options(cfg):
    return [
        "v8-control",
        *(
            f"{name}-{round(100 * p)}"
            for name in FAMILIES
            for p in cfg["scales"]
            if name != "price" or p != 1
        ),
        "quality-factor",
        "quality-pair",
        "quality-joint",
    ]


def incumbent(parts, groups, choices, available, ref, menu=None):
    return predict(parts, available, groups, choices, ref, menu)


def gaps(parts, groups, choices, anchor, menu):
    ids = np.asarray(choices)[groups]
    # The final menu slot is a reference fallback, with no tunable price.
    p, r, h = menu[np.minimum(ids, len(menu) - 1)].T[:, :, None]
    mu, base, se, dq, dc = parts
    quality = np.clip(mu + h * dq, 0, 1)
    cost = np.maximum(0, base + h * dc)
    row = np.arange(len(groups))

    def diff(a):
        return a - a[row, anchor, None]

    return diff(quality), -diff(cost), -r * diff(se), p, ids == len(menu)


def actions(parts, groups, choices, available, anchor, estimates, cfg, menu=None):
    """Compare candidates against the same incumbent. No dependence on batch composition."""
    if menu is None:
        menu = recipes()
    row = np.arange(len(groups))
    if not available[row, anchor].all():
        raise ValueError("Unavailable incumbent")
    dq, save, risk, p, fallback = gaps(parts, groups, choices, anchor, menu)
    qa, ca, prob, loss, up, sb, support = estimates
    known = support > 0
    aq = np.where(known, qa - qa[row, anchor, None], dq)
    sa = np.where(known, ca[row, anchor, None] - ca, save)
    bq = np.where(known, up - loss, dq)
    sb = np.where(known, sb, save)
    joint_q = 0.5 * dq + 0.25 * (aq + bq)
    joint_s = 0.5 * save + 0.25 * (sa + sb)
    # Penalize potential loss even when the positive and negative tails cancel.
    downside = np.where((joint_s > 0) & known, 0.035 * prob + 0.08 * loss, 0.0)
    values = {
        "price": (dq, save),
        "factor": (0.6 * dq + 0.4 * aq, 0.6 * save + 0.4 * sa),
        "pair": (0.6 * dq + 0.4 * bq, 0.6 * save + 0.4 * sb),
        "joint": (joint_q, joint_s),
        "guard": (joint_q - downside, joint_s),
        "cost": (dq, joint_s),
    }
    predictions = [anchor]
    for name, (q, c) in values.items():
        for scale in cfg["scales"]:
            if name == "price" and scale == 1:
                continue
            value = q + risk + (p * scale) * c
            pred = np.where(available, value, -np.inf).argmax(axis=1)
            predictions.append(np.where(fallback, anchor, pred))
    for value in (aq, bq, joint_q):
        predictions.append(np.where(available, value, -np.inf).argmax(axis=1))
    table = np.asarray(predictions, np.int16)
    if len(table) != len(options(cfg)) or not available[row, table].all():
        raise ValueError("Invalid routing menu")
    return table


def select(table, groups, policy):
    ids = np.asarray(policy)[groups]
    if (ids < 0).any() or (ids >= len(table)).any():
        raise ValueError("Invalid policy")
    return table[ids, np.arange(len(groups))]
