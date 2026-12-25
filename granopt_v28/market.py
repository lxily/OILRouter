"""A learned price sweep with separate utility calibration for each region."""
from dataclasses import dataclass
from itertools import product

import numpy as np
import yaml

from granopt.common import ROOT
from .difficulty import fit, predict

CONFIG = ROOT/"v28.yaml"


@dataclass
class Catalog:
    spec: dict
    rates: list
    recipes: list
    names: list

    @classmethod
    def load(cls, path=CONFIG):
        s = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
        if set(s) != {"grid", "difficulty", "sensitivity", "uncertainty",
                      "neighborhood", "regularization"}:
            raise ValueError("Unexpected parameters")
        grid = s["grid"]
        lo, hi, step = grid["from"], grid["to"], grid["steps"]
        if (not all(type(k) is int for k in (lo, hi, step, s["neighborhood"]))
                or not -32 <= lo < hi <= 32 or not 1 <= step <= 16 or s["neighborhood"] < 0):
            raise ValueError("Invalid exchange rates")
        for a,b in s["difficulty"]:
            if not (0 <= a <= 1 and 0 <= b <= 1):
                raise ValueError("Invalid difficulty weights")
        if (len(s["regularization"]) != 2 or not s["difficulty"]
                or any(not s[key] or not np.isfinite(s[key]).all() or min(s[key]) < 0
                       for key in ("regularization","uncertainty","sensitivity"))
                or min(s["regularization"]) <= 0 or 0 not in s["uncertainty"]):
            raise ValueError("Invalid regularization")
        rates = [0., *np.exp2(np.arange(lo*step,hi*step+1)/step).tolist(), None]
        recipes = [(a,b,scale,risk,local)
                   for (a,b),scale,risk in product(s["difficulty"],s["sensitivity"],s["uncertainty"])
                   for local in ([False,True] if risk else [False])]
        names = [f"{label}-{i:02}" for label in ("pooled","regional","local")
                 for i in range(len(rates))]
        return cls(s, rates, recipes, names)


def calibrate(cfg, d, style, group, scores):
    lo, hi = cfg.spec["regularization"]
    # Costs are more predictable than pairwise quality gaps. Use separate regularization.
    small = fit(d, style, group, scores, lo)
    large = fit(d, style, group, scores, hi)
    for a,b in zip(small["heads"],large["heads"],strict=True):
        m = d.available.shape[1]
        a["weights"] = np.column_stack((np.asarray(b["weights"])[:, :m],
                                         np.asarray(a["weights"])[:, m:])).tolist()
    return small


def forecasts(learned, style, group, x, allowed, ref):
    e, q, c = predict(learned, style, group, x, allowed)
    denominator = np.where(e.allowed,e.prior,-np.inf).max(1).clip(1.e-6)
    confidence = (e.prior[:,ref]/denominator).clip(0.,1.)[:,None]**2
    return e, q, c, confidence


def score(prediction, recipe):
    e,q,c,confidence = prediction
    alpha,beta,strength,risk,local = recipe
    skill = e.prior + strength*((1-alpha)*e.scores + alpha*q - e.prior)
    cost = (1-beta)*e.bills + beta*c
    penalty = risk * e.uncertainty
    return skill - (penalty*confidence if local else penalty), cost


def decisions(prediction, recipe, rates):
    q,c = score(prediction, recipe)
    mask = prediction[0].allowed
    return np.stack([np.where(mask, -c if v is None else q-v*c, -np.inf).argmax(1)
                     for v in rates]).astype(np.int16)


def apply(cfg, policy, pred, groups):
    # Compute only the recipes that survive training selection.
    kept = np.asarray(policy["choices"],int)[:, :, groups]
    result = np.full(kept.shape, -1, np.int16)
    for j in np.unique(kept):
        mask = kept == j
        loc = np.where(mask)
        ks, inverse = np.unique(loc[1],return_inverse=True)
        ids = decisions(pred,cfg.recipes[j],[cfg.rates[k] for k in ks])
        result[loc] = ids[inverse,loc[2]]
    if (result < 0).any() or not pred[0].allowed[np.arange(len(groups)),result].all():
        raise ValueError("Invalid routes")
    return result.reshape(len(cfg.names), len(groups))
