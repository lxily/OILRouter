"""Disjoint, prompt-only opportunities to release or reinvest funds."""

from dataclasses import dataclass

import numpy as np

from granopt_v6.bank import recipes
from granopt_v16.selector import gaps


@dataclass
class Offers:
    block: np.ndarray
    table: np.ndarray
    forecast: np.ndarray
    saving: np.ndarray


def opportunities(source, groups, available, valid, quality, saving, forecast, cfg):
    """Give each prompt exactly one role. Coordinate 2g releases, 2g+1 reinvests."""
    rates = np.asarray(cfg["rates"], float)
    if not len(rates) or rates[0] <= 0 or np.any(np.diff(rates) <= 0):
        raise ValueError("Exchange rates must be positive and increasing")
    row = np.arange(len(groups))
    if not available[row, source].all():
        raise ValueError("Unavailable starting model")
    # The two price breakpoints tell us which side first becomes worth switching.
    legal = available & valid & (np.abs(saving) > 1e-7)
    legal[row, source] = False
    down = legal & (saving > 0)
    up = legal & (saving < 0) & (quality > 0)
    level = np.divide(-quality, saving, out=np.zeros_like(quality, dtype=float), where=legal)
    buy = np.where(up, level, -np.inf).max(axis=1)
    sell = np.where(down, level, np.inf).min(axis=1)
    pivot = cfg["pivot"]
    gain = quality + pivot * saving
    receivers = (buy - pivot) > (pivot - sell)
    # When both are profitable at the pivot, prefer the larger absolute surplus.
    both = (sell <= pivot) & (buy >= pivot)
    receivers[both] = (
        np.where(up, gain, -np.inf).max(axis=1) > np.where(down, gain, -np.inf).max(axis=1)
    )[both]
    active = np.where(receivers[:, None], up, down)
    actions = [source]
    for price, bid in zip(rates, rates[::-1], strict=True):
        multiplier = np.where(receivers, bid, price)
        score = np.where(active, quality + multiplier[:, None] * saving, -np.inf)
        best = score.argmax(axis=1)
        actions.append(np.where(score[row, best] > 1e-12, best, source))
    table = np.asarray(actions, np.int16)
    if not available[row, table].all():
        raise ValueError("Invalid exchange")
    return Offers(
        2 * groups + receivers.astype(int),
        table,
        np.where(table != source, forecast[row, table], 0.0),
        np.where(table != source, saving[row, table], 0.0),
    )


def menus(parts, groups, parent, controls, old, revised, available, cfg):
    """Estimate directed effects from the exact V16 incumbent for each prompt."""
    current = controls[0]
    first = controls[-1]
    q, c, risk, _, fallback = gaps(parts, groups, parent, first, recipes())
    qa, ca, prob, loss, up, sb, support = old
    row = np.arange(len(groups))

    def delta(x):
        return x - x[row, current, None]

    a = qa - qa[row, first, None]
    b = ca[row, first, None] - ca
    oq = 0.5 * q + 0.25 * (np.where(support, a, q) + np.where(support, up - loss, q))
    oc = 0.5 * c + 0.25 * (np.where(support, b, c) + np.where(support, sb, c))
    old_penalty = np.where((oc > 0) & (support > 0), 0.035 * prob + 0.08 * loss, 0)
    old_utility = delta(oq + risk - old_penalty)
    fail, negative, positive, dc, observed = revised
    legal = (observed > 0) & ~fallback[:, None]
    new_q = 0.5 * delta(q) + 0.25 * (delta(qa) + positive - negative)
    new_c = 0.5 * delta(c) + 0.25 * (-delta(ca) + dc)
    directional = new_q + delta(risk) - np.where(new_c > 0, 0.035 * fail + 0.08 * negative, 0.0)
    estimates = {
        "margin": (old_utility, delta(oc)),
        "directed": (directional, new_c),
        "capped": (old_utility, delta(oc)),
        "insured": (directional, new_c),
        "blend": (
            0.5 * (old_utility + directional) - 0.25 * delta(risk),
            0.5 * (delta(oc) + new_c),
        ),
    }
    for name in cfg["variants"]:
        value, saving = estimates[name]
        mask = legal
        if name == "capped":
            # Bound both net and gross predicted losses per downgrade.
            allow = (new_q >= -0.10) & (negative - positive <= 0.12) & (negative <= 0.20)
            mask = legal & ((saving < 0) | allow)
        elif name == "insured":
            # The largest allowed price still cannot cover a large score loss.
            # Limit credit in the decision, while accounting the full change below.
            value = value - np.maximum(0.0, negative - 0.14) * 0.25
            mask = legal & ((saving < 0) | ((new_q >= -0.085) & (negative - positive <= 0.10)))
        effective = np.minimum(saving, 0.85) if name == "insured" else saving
        offer = opportunities(current, groups, available, mask, value, effective, new_q, cfg)
        offer.saving = np.where(offer.table != current, saving[row, offer.table], 0.0)
        yield name, offer


def apply_policy(table, block, levels):
    ids = np.asarray(levels)[block]
    if (ids < 0).any() or (ids >= len(table)).any():
        raise ValueError("Bad exchange depth")
    return table[ids, np.arange(len(block))]
