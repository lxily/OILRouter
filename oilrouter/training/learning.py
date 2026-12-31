"""Fit one bidirectional search rule and its operating price from paired OOF outcomes."""

from dataclasses import asdict
from math import ceil, sqrt

import numpy as np
from scipy.optimize import nnls
from scipy.stats import qmc

from ..config import Search
from ..data import task_weights
from ..model.feedback import Feedback
from ..storage import SIGNALS, SIZE
from . import matching, search


def calibrate(d, data):
    """Estimate relative reply reliability and a price interval in observed units."""
    valid = data["valid"] & d.available
    prior, cost = data["neutral"], data["cost"]
    if not valid.any(1).all():
        raise ValueError("Training row without a candidate")

    def centered(x):
        mu = np.where(valid, x, 0.0).sum(1) / valid.sum(1)
        return (x - mu[:, None])[valid]

    design = np.column_stack([centered(prior), centered(data["observed"])])
    a, b = nnls(design, centered(d.y))[0]
    confidence = float(np.clip(b / a, 0, 2)) if a > 0 else 1.0
    spread = np.nanstd(np.where(valid, prior, np.nan), axis=1)
    typical = np.nanmedian(np.where(valid, cost, np.nan), axis=1)
    slopes = spread / np.maximum(typical, np.finfo(float).eps)
    positive = slopes[slopes > 0]
    if not len(positive):
        positive = 1 / np.maximum(typical, np.finfo(float).eps)
    low, high = np.quantile(positive, [0.25, 0.75])
    if low == high:
        low, high = low / 2, high * 2
    return confidence, float(low), float(high)


def resample(d, seed):
    """One unperturbed row plus paired, task-stratified bootstrap weights in pp."""
    rng = np.random.default_rng(seed)
    tasks = np.unique(d.task)
    weights = np.zeros((1 + ceil(sqrt(len(d.task))), len(d.task)))
    for task in tasks:
        rows = np.flatnonzero((d.task == task) & d.available[:, d.ref])
        n = len(rows)
        if n < 2:
            raise ValueError("Insufficient common support for the reference")
        weights[0, rows] = 1
        weights[1:, rows] = rng.multinomial(n, np.full(n, 1 / n), size=len(weights) - 1)
        weights[:, rows] *= 100 / (len(tasks) * n)
    return weights


def trials(models, confidence, count):
    """Cover the feasible mixing coefficients without an enumerated profile list."""
    # Skip the all-zero corner of the digital net. Ordering is seed independent.
    points = qmc.Sobol(8, scramble=False).random_base2(count.bit_length())[1 : count + 1]
    for prior, calibration, hold, opening, match, rescue, reprice, depth in points.tolist():
        yield Search(
            calls=2 + int(depth * (models - 1)),
            caution=2 * prior,
            opening=0.25 + 0.75 * opening,
            calibration=calibration,
            match=match,
            rescue=rescue,
            reprice=reprice,
            hold=hold,
            feedback=1,
            agreement=confidence,
            confidence=confidence,
        )


def crossing(gaps, bills):
    """Interpolate only for trial ranking. Serving always uses a replayed price."""
    order = np.argsort(bills, kind="stable")
    x = gaps[order]
    ok = x >= 0
    first = ok.argmax(axis=0)
    col = np.arange(len(first))
    above = x[first, col]
    below = np.where(np.arange(len(order))[:, None] < first, x, -np.inf).argmax(0)
    lower = x[below, col]
    step = np.divide(above, above - lower, out=np.zeros_like(above), where=above > lower)
    result = bills[order[first]] - step * (bills[order[first]] - bills[order[below]])
    return np.where(ok.any(0), result, np.inf)


def average(profiles, losses):
    """Average the coefficients of the leading square-root number of feasible trials."""
    medians = np.median(losses, axis=1)
    ix = np.argsort(medians, kind="stable")
    elite = ix[np.isfinite(medians[ix])][: ceil(sqrt(len(profiles)))]
    if not len(elite):
        raise ValueError("No trial reached training parity on a majority of resamples")
    values = {}
    for key in ("calls", "caution", "calibration", "opening", "match", "rescue", "reprice", "hold"):
        values[key] = float(np.mean([getattr(profiles[i], key) for i in elite]))
    values["calls"] = round(values["calls"])
    profile = Search(
        **values, feedback=1, confidence=profiles[0].confidence, agreement=profiles[0].agreement
    )
    return profile, elite.tolist()


def fit_feedback(d, data, model, confidence, rates):
    """Fit stage effects from all eligible observations and trace counterfactual starts."""
    fold = data["fold"]
    count = np.zeros_like(d.cost)

    def parameters(mask):
        return dict(adjustments=search.adjustments(d, data, count, mask), trees=[])

    heads = [Feedback.load(parameters(fold != f)) for f in range(len(model["distributions"]))]
    final = parameters(fold >= 0)
    anchor = Search(
        d.y.shape[1], 0, agreement=confidence, confidence=confidence, calibration=1, feedback=1
    )
    matching.fit(d, data, model, final, heads, anchor=anchor, rates=rates)
    return final, heads


def paired(d, ids, weights):
    rows = np.arange(len(d.task))
    if (ids < 0).any() or (ids >= d.y.shape[1]).any() or not d.available[rows, ids].all():
        raise ValueError("Ineligible training decision")
    chosen = d.y[rows, ids]
    if not np.isfinite(chosen).all():
        raise ValueError("Missing training outcome")
    delta = np.where(d.available[:, d.ref], chosen - d.y[:, d.ref], 0)
    gaps = delta @ weights.T
    deviation = np.abs(gaps[:, 1:] - gaps[:, :1]).mean(1)
    return gaps, deviation


def dispersion(samples):
    """Mean absolute difference over all distinct bootstrap pairs, without a square matrix."""
    n = samples.shape[1]
    if n < 2:
        raise ValueError("Need at least two bootstrap draws")
    return np.sort(samples, axis=1) @ (2 * np.arange(n) - n + 1) / (n * (n - 1) / 2)


def select_prices(records):
    """Minimize replayed bills using the empirical one- or two-sample uncertainty."""
    gap, risk, spread, usd = (
        np.asarray([r[k] for r in records], float) for k in ("gap", "risk", "spread", "usd")
    )
    if (
        not np.isfinite([gap, risk, spread, usd]).all()
        or (risk < 0).any()
        or (spread < 0).any()
        or (usd < 0).any()
    ):
        raise ValueError("Invalid learned price evidence")
    safe = gap - risk
    result = {}
    for key, score in (("auto", safe), ("robust", np.minimum(safe, gap - spread))):
        ok = np.flatnonzero(score >= 0)
        if not len(ok):
            raise ValueError(f"No feasible training price for {key}")
        result[key] = int(ok[np.lexsort((-score[ok], usd[ok]))[0]])
    return result


def evaluate_prices(d, data, model, profile, rates, heads, weights):
    ids, paid = search.evaluate(d, data, model, profile, rates, heads)
    gaps, risk = paired(d, ids, weights)
    spread = dispersion(gaps[:, 1:]).clip(0)
    quality = d.y[np.arange(len(d.task)), ids] @ (100 * task_weights(d.task))
    bills = paid.sum(axis=1) * SIZE / len(d.task)
    return [
        dict(accuracy=float(a), usd=float(u), gap=float(g), risk=float(e), spread=float(w))
        for a, u, g, e, w in zip(quality, bills, gaps[:, 0], risk, spread, strict=True)
    ]


def fit(d, data, model, options):
    seed = model["source"]["seed"]
    if "text" not in data:
        with np.load(SIGNALS / str(seed) / "signals.npz") as z:
            data["text"] = z["text"]
    models = d.y.shape[1]
    confidence, low, high = calibrate(d, data)
    costs = np.geomspace(low, high, models)
    feedback, heads = fit_feedback(d, data, model, confidence, costs)
    weights = resample(d, seed)
    candidates = list(trials(models, confidence, options["trials"]))
    losses = []
    for candidate in candidates:
        ids, paid = search.evaluate(d, data, model, candidate, costs, heads)
        gaps, risk = paired(d, ids, weights)
        losses.append(crossing(gaps[:, 1:] - risk[:, None], paid.mean(1) * SIZE))
    profile, elite = average(candidates, losses)
    # The exported sample count does not enter the fit or either price decision.
    rates = np.r_[0.0, np.geomspace(low, high, models**2)]
    records = evaluate_prices(d, data, model, profile, rates, heads, weights)
    chosen = select_prices(records)
    return dict(
        profile=asdict(profile),
        elite=elite,
        rates=rates.tolist(),
        calibration=records,
        selected=chosen,
        feedback=feedback,
    )
