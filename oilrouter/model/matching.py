"""Match candidate models to prompts and to already observed answers."""

from dataclasses import dataclass

import numpy as np


def opportunities(offer, quality, cost, rate):
    """Compare each model with the best other admissible start for this request."""
    n, m = offer.shape
    r = np.arange(n)
    top = offer.argmax(1)
    other = offer.copy()
    other[r, top] = -np.inf
    alt = other.argmax(1)
    alt = np.where(np.isfinite(other[r, alt]), alt, top)
    rival = np.broadcast_to(top[:, None], offer.shape).copy()
    rival[r, top] = alt
    ix = (r[:, None], rival)
    gap = offer - offer[ix]
    dc = cost - cost[ix]
    dq = quality - quality[ix]
    # The signed lead is the model's opportunity against the actual substitute.
    features = np.stack((np.ones_like(gap), gap / 0.1, dq / 0.1, rate * dc / 0.1), axis=2).clip(
        -3, 3
    )
    return rival, gap, dc, features


@dataclass
class Matcher:
    rates: np.ndarray
    paths: np.ndarray
    value: np.ndarray
    charge: np.ndarray
    ratio: np.ndarray

    @classmethod
    def load(cls, obj):
        return cls(**{k: np.asarray(obj[k], float) for k in cls.__annotations__})

    def choose(self, opening, prior, cost, group, prices, strength):
        """Blend the request ranking with each model's historical path advantage."""
        choices = np.empty(opening.shape[:2], np.int16)
        for k, (price, base) in enumerate(zip(prices, opening, strict=True)):
            _, gap, _, x = opportunities(base, prior, cost, price)
            j = np.searchsorted(self.rates, price).clip(1, len(self.rates) - 1)
            lo, hi = self.rates[j - 1 : j + 1]
            a = np.clip((price - lo) / (hi - lo), 0.0, 1.0)
            weights = (1 - a) * self.paths[j - 1] + a * self.paths[j]
            coef = weights[..., 0] - price * weights[..., 1]
            adjustment = np.einsum("ijk,ijk->ij", x, coef[group])
            # For the top two, each estimate is relative to the other. Split the
            # correction between them and avoid large extrapolations outside support.
            shift = 0.5 * strength * adjustment.clip(-0.16, 0.16)
            choices[k] = (base + np.where(abs(gap) <= 0.2, shift, 0.0)).argmax(1)
        return choices

    def revise(self, offers, group, current, confidence, length, best, cost, prices, profile, head):
        """Estimate the benefit and price of testing each remaining challenger."""
        z = head.standardize(group, current, confidence, length)
        x = np.column_stack((np.ones(len(z)), z))

        def predict(matrix):
            return np.einsum("ij,ijk->ik", x, matrix[group, current])

        price = prices[:, None] * cost
        change = np.zeros_like(price)
        if profile.reprice:
            ratio = (self.ratio[group] + predict(self.charge)).clip(0.5, 2.5)
            change = profile.reprice * price * (ratio - 1.0)
        if not profile.rescue:
            return offers - change
        gain = predict(self.value).clip(-0.25, 0.5)
        # A model must earn the price of its call even if the incumbent wins.
        revised = best[:, None] + gain - price
        eligible = np.isfinite(offers)
        combined = (1 - profile.rescue) * np.where(eligible, offers, 0.0) + profile.rescue * revised
        return np.where(eligible, combined - change, -np.inf)
