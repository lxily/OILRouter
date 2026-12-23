"""A single price multiplier controls the score versus cost trade-off."""

import numpy as np

from granopt.common import ROOT, read_json
from granopt_v6.bank import recipes
from granopt_v16.prepare import config as regional_config
from granopt_v16.selector import actions, gaps, incumbent, options

SETTINGS = ROOT / "v21.json"
SPECS = read_json(SETTINGS)
NAMES = tuple(row["name"] for row in SPECS)
PRICES = {row["name"]: row["rate"] for row in SPECS if row["family"] == "price"}
REGIONAL = tuple(row["name"] for row in SPECS if row["family"] == "regional")
EXCHANGES = tuple(row["name"] for row in SPECS if row["family"] == "exchange")
DEFAULT = "plain-guard-135"
LEGACY = "minus-5pp"
if len(NAMES) != len(set(NAMES)) or set(NAMES) != set(PRICES) | set(REGIONAL) | set(EXCHANGES) | {
    LEGACY
}:
    raise ValueError("Invalid portfolio")


def utilities(parts, groups, parent, available, ref, estimates):
    """Reuse the V16 joint score. Estimate an absolute price without extrapolating to zero."""
    menu = recipes()
    anchor = incumbent(parts, groups, parent, available, ref, menu)
    dq, _, _, _, _ = gaps(parts, groups, parent, anchor, menu)
    qa, ca, _, loss, up, _, support = estimates
    known = support > 0
    aq = np.where(known, qa - qa[np.arange(len(anchor)), anchor, None], dq)
    bq = np.where(known, up - loss, dq)
    quality = 0.5 * dq + 0.25 * (aq + bq)
    # Both predictors normalize costs to the training reference bill and macro weights.
    # Shrink small conditional estimates towards the regional model cost.
    base = parts[1]
    conditional = 0.5 * (base + parts[4] + ca)
    price = 0.5 * base + 0.5 * np.clip(conditional, 0.20 * base, 3.0 * base)
    return quality, price


def choose(quality, price, available, rates):
    if (
        quality.shape != available.shape
        or price.shape != quality.shape
        or not available.any(axis=1).all()
    ):
        raise ValueError("Invalid shapes or empty candidate set")
    if (
        not (np.isfinite(quality[available]).all() and np.isfinite(price[available]).all())
        or (price[available] < 0).any()
    ):
        raise ValueError("Invalid model prediction")
    for name, rate in rates.items():
        if rate is None:
            cheapest = np.where(available, price, np.inf).min(axis=1, keepdims=True)
            utility = np.where(price == cheapest, quality, -np.inf)
        else:
            if rate < 0 or not np.isfinite(rate):
                raise ValueError("Invalid cost multiplier")
            utility = quality - rate * price
        yield name, np.where(available, utility, -np.inf).argmax(axis=1)


def shared(parts, groups, parent, available, ref, estimates):
    score, cost = utilities(parts, groups, parent, available, ref, estimates)
    pred = dict(choose(score, cost, available, PRICES))
    cfg = regional_config()["search"]
    menu = recipes()
    anchor = incumbent(parts, groups, parent, available, ref, menu)
    table = actions(parts, groups, parent, available, anchor, estimates, cfg, menu)
    names = options(cfg)
    if not np.array_equal(pred["quality-joint"], table[names.index("quality-joint")]):
        raise ValueError("Quality endpoint changed")
    pred.update({tag: table[names.index(tag)] for tag in REGIONAL})
    return pred
