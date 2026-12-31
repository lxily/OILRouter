"""Search over model calls. Training, interactive routing and archive replay share this loop."""

from dataclasses import dataclass

import numpy as np

from .model.agreement import DISCOUNT
from .model.feedback import TEXT_COLUMNS
from .model.ranking import rerank
from .policy import reservations


@dataclass
class Batch:
    neutral: np.ndarray
    cautious: np.ndarray
    cost: np.ndarray
    valid: np.ndarray
    group: np.ndarray

    def take(self, i):
        return Batch(self.neutral[i], self.cautious[i], self.cost[i], self.valid[i], self.group[i])


@dataclass
class Evidence:
    """Training has all observations. Serving fills cells only upon a paid request."""

    observed: np.ndarray
    text: np.ndarray
    links: np.ndarray
    relation: np.ndarray | None = None

    def reveal(self, rows, models, prefix):
        pass


@dataclass
class Decisions:
    winner: np.ndarray
    path: np.ndarray

    def result(self, price, row):
        return int(self.winner[price, row]), tuple(int(j) for j in self.path[price, row] if j >= 0)

    def bills(self, fees):
        rows = np.arange(len(fees))
        paid = np.zeros(self.winner.shape)
        for j in self.path.transpose(2, 0, 1):
            paid += np.where(j >= 0, fees[rows, j], 0.0)
        return paid


def features(batch, bank, prior, rows, current, nxt, rate, offer, best, prefix, depth, regions):
    """Features at a decision boundary, before buying the proposed next reply."""
    g = batch.group[rows]
    m = prior.shape[1]
    step = prefix.shape[1]
    obs = bank.observed[rows, current]
    q = prior[rows, current]
    alt = prior[rows, nxt]
    c = batch.cost[rows, nxt]
    previous = bank.observed[rows[:, None], prefix]
    return np.column_stack(
        [
            np.full(len(rows), step),
            rate,
            np.full(len(rows), depth),
            np.eye(regions)[g],
            np.eye(m)[current],
            np.eye(m)[nxt],
            best,
            obs,
            best - (q + obs),
            q,
            alt,
            alt - q,
            alt - best,
            offer,
            offer - best,
            c,
            rate * c,
            batch.cost[rows, current],
            batch.neutral[rows, nxt] - batch.cautious[rows, nxt],
            np.minimum(previous.min(1), 0),
            np.maximum(previous.max(1), 0),
            previous.mean(1),
            bank.text[rows, current][:, TEXT_COLUMNS],
        ]
    )


def search(batch, bank, profile, rates, samples, feedback=None, collect=None, *, start=None):
    """One active row per price and request. Changes affect only uncalled candidates."""
    prior = profile.prior(batch.neutral, batch.cautious)
    n, m = prior.shape
    depth = min(profile.calls, m)
    prices = np.asarray(rates, float)
    cost = batch.cost
    if profile.calibration:
        cost = feedback.prices(batch.group, cost, profile.calibration)
    offers = reservations(prices, prior, cost, batch.valid, batch.group, samples).reshape(-1, m)
    first = None
    if start is not None:
        if start.shape != (len(prices), n) or not np.issubdtype(start.dtype, np.integer):
            raise ValueError("Invalid initial actions")
        first = start.ravel()
        if (first < 0).any() or (first >= m).any() or not batch.valid[np.arange(n), start].all():
            raise ValueError("Invalid first model")
    elif profile.opening != 1.0 or profile.match:
        # Only the first decision uses this penalty. Subsequent offers retain the true rate.
        opening = reservations(
            prices * profile.opening, prior, cost, batch.valid, batch.group, samples
        )
        if profile.match:
            first = feedback.matcher.choose(
                opening, prior, cost, batch.group, prices, profile.match
            ).ravel()
        else:
            first = opening.reshape(-1, m).argmax(1)
    size = len(offers)
    path = np.full((size, depth), -1, np.int16)
    winner = np.full(size, -1, np.int16)
    best = np.full(size, -np.inf)
    votes = np.zeros((size, depth))
    active = np.arange(size)
    for step in range(depth):
        if not len(active):
            break
        if step and (profile.rescue or profile.reprice):
            rows = active % n
            current = winner[active]
            live = feedback.matcher.revise(
                offers[active],
                batch.group[rows],
                current,
                bank.observed[rows, current],
                bank.text[rows, current, 3],
                best[active],
                cost[rows],
                prices[active // n],
                profile,
                feedback,
            )
            proposed = live.argmax(1)
            reservation = live[np.arange(len(live)), proposed]
        else:
            proposed = first if not step and first is not None else offers[active].argmax(1)
            reservation = offers[active, proposed]
        if step and profile.relative:
            # Use the incumbent's predicted price as a scale for the stopping
            # margin only. All calls still incur their full charge.
            incumbent = cost[active % n, winner[active]]
            reservation += profile.relative * prices[active // n] * incumbent
        accept = reservation > best[active]
        active, proposed, reservation = active[accept], proposed[accept], reservation[accept]
        if not len(active):
            break
        rows = active % n
        if step and (collect is not None or profile.guard is not None):
            x = features(
                batch,
                bank,
                prior,
                rows,
                winner[active],
                proposed,
                prices[active // n],
                reservation,
                best[active],
                path[active, :step],
                depth,
                len(samples),
            )
            if collect is not None:
                collect(step, active, rows, winner[active], x)
            if profile.guard is not None:
                keep = feedback.keep(x, profile.guard)
                active, rows, proposed = active[keep], rows[keep], proposed[keep]
                if not len(active):
                    break
        if not batch.valid[rows, proposed].all():
            raise ValueError("Ineligible model in search")
        # Commit the charge and retire the candidate before looking at its reply.
        path[active, step] = proposed
        offers[active, proposed] = -np.inf
        pool = path[active, : step + 1]
        bank.reveal(rows, proposed, pool[:, :step])
        if step and profile.agreement:
            for t in range(step):
                old = pool[:, t]
                votes[active, t] += profile.agreement * bank.links[rows, old, proposed]
                votes[active, step] += profile.agreement * bank.links[rows, proposed, old]
        scores = (
            prior[rows[:, None], pool] + profile.confidence * bank.observed[rows[:, None], pool]
        )
        scores += votes[active, : step + 1] / max(1, step) ** DISCOUNT
        if not np.isfinite(scores).all():
            raise ValueError("Incomplete paid prefix")
        ix = scores.argmax(1)
        winner[active] = pool[np.arange(len(rows)), ix]
        best[active] = scores[np.arange(len(rows)), ix]
        if profile.hold and step + 1 < depth:
            # Keep confidence for stopping separate from the paid answer ranking.
            best[active] += profile.hold * bank.observed[rows, winner[active]]
        if profile.feedback and step + 1 < depth:
            signal = feedback.update(
                batch.group[rows],
                proposed,
                bank.observed[rows, proposed],
                bank.text[rows, proposed, 3],
            )
            offers[active] += profile.feedback * signal / np.sqrt(step + 1)
    if (winner < 0).any():
        raise ValueError("Empty search")
    decisions = Decisions(winner.reshape(-1, n), path.reshape(-1, n, depth))
    if profile.rerank:
        rerank(batch, bank, prior, len(samples), decisions, feedback.ranker)
    return decisions
