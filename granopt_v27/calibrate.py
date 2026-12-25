"""Calibrate the value of switching using only cross-fitted training estimates."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import nnls

from granopt.data import reference, task_weights
from granopt_v26.prepare import SIZE

# Corresponding quality and cost columns of the training-only predictor.
QUALITY = [2, 5, 7, 9, 11, 13, 15, 17]
COST = [k+1 for k in QUALITY]


def relative(a, valid):
    """Remove difficulty common to the eligible models on the same request."""
    return np.where(valid, a - np.where(valid, a, 0.).sum(-1, keepdims=True)
                    / valid.sum(-1, keepdims=True).clip(1), 0.)


def signals(scores, price):
    cols = COST if price else QUALITY
    terms = scores[cols] - scores[int(price)]
    if not price:
        terms = np.concatenate([terms, scores[4:5]])
    return terms


def coefficients(x, target, valid, prices):
    # Regress differences between candidates, retaining a common bill level for costs.
    if not prices:
        x, target = relative(x, valid), relative(target, valid)
    A = x[:, valid].T.astype(float)
    b = target[valid].astype(float)
    # A nonnegative fit with diagonal regularization shrinks noisy experts.
    noise = np.linalg.norm(b) / np.sqrt(max(1, len(target)))
    eye = np.eye(A.shape[1]) * max(noise, 1.e-6)
    beta = nnls(np.vstack([A, eye]), np.r_[b, np.zeros(len(eye))])[0]
    return beta / max(1, beta.sum())


def fit(data, region, scores):
    regions = np.unique(data.task)
    scale = len(regions)*SIZE/(100*len(region))
    result = []
    for j, t in enumerate(regions):
        ix = np.flatnonzero(region == j)
        p = scores[:, ix]
        ok = data.available[ix] & (p[19] > 0)
        y = data.y[ix]
        bill = data.cost[ix] * (scale * (data.task == t).sum())
        q = coefficients(signals(p, False), y-p[0], ok, False)
        c = coefficients(signals(p, True), bill-p[1], ok, True)
        # Paired uncertainty is estimated from observed substitutions only.
        h = data.task == t
        outcomes, available = data.y[h], data.available[h]
        ref = reference(available, data.ref)
        diff = outcomes - outcomes[np.arange(len(ref)), ref, None]
        error = np.sqrt(np.where(available, diff*diff, 0.).sum(0)) / available.sum(0).clip(1)
        result.append({"quality": q.tolist(), "cost": c.tolist(), "uncertainty": error.tolist()})
    return result


@dataclass
class Estimate:
    prior: np.ndarray
    prices: np.ndarray
    scores: np.ndarray
    bills: np.ndarray
    uncertainty: np.ndarray
    allowed: np.ndarray

    @classmethod
    def predict(cls, learned, group, x, allowed):
        scored = x[0].astype(float)
        cost = x[1].astype(float)
        error = np.empty_like(scored)
        for j in np.unique(group):
            ix = np.flatnonzero(group == j)
            head = learned[j]
            p = x[:, ix]
            scored[ix] += np.einsum("k,knm->nm", head["quality"], signals(p, False))
            cost[ix] += np.einsum("k,knm->nm", head["cost"], signals(p, True))
            error[ix] = head["uncertainty"]
        valid = allowed & (x[19] > 0)
        valid[~valid.any(1)] = allowed[~valid.any(1)]
        if not valid.any(1).all():
            raise ValueError("Empty pool")
        # A small positive floor avoids routing to implausibly free expensive calls.
        return cls(x[0], x[1], scored, np.maximum(cost, .125*x[1]), error, valid)

    def choose(self, rates, risk, strength=1., adaptive=False):
        penalty = risk*self.uncertainty
        if adaptive:
            # Distinguish a tie on a reliably solved task from a weak reference.
            ref = np.where(self.uncertainty == 0, self.prior, 0.).max(1, keepdims=True)
            best = np.where(self.allowed, self.prior, -np.inf).max(1, keepdims=True)
            penalty = penalty * (ref / np.maximum(best, 1.e-6))**2
        quality = self.prior + strength*(self.scores - self.prior) - penalty
        return np.stack([np.where(self.allowed, -self.bills if lam is None else
                                  quality - lam*self.bills, -np.inf).argmax(1)
                         for lam in rates]).astype(np.int16)


def validate(data, root, trials, rates, k):
    out = np.full((len(trials), len(rates), len(data.task)), -1, np.int16)
    rows = np.arange(len(data.task))
    for f in range(k):
        with np.load(root / f"outer-{f}.npz") as rec:
            train, valid = rec["train"], rec["valid"]
            if (not np.array_equal(np.sort(np.r_[train, valid]), rows)
                    or (out[..., valid] >= 0).any()):
                raise ValueError("Bad outer split")
            coef = fit(data.take(train), rec["random_g"], rec["random"])
            prediction = Estimate.predict(coef, rec["valid_g"], rec["scores"], data.available[valid])
            for j, trial in enumerate(trials):
                out[j][:, valid] = prediction.choose(rates, *trial)
    if (out < 0).any() or not data.available[rows, out].all():
        raise ValueError("Invalid validation decision")
    score = data.y[rows, out] @ (100 * task_weights(data.task))
    cost = data.cost[rows, out].sum(2) * SIZE/len(rows)
    return score, cost, out
