"""Two-scenario budget ledger for disjoint conditional policy edits."""

from dataclasses import dataclass

import numpy as np

EPS = 1e-12
MIN_BUY = 0.001
MIN_SHARE = 0.10


def one_side(d, k, start):
    coords = np.arange(start, d, 2)
    rules = np.zeros((len(coords) * (k - 1), d), dtype=np.int16)
    rules[np.arange(len(rules)), np.repeat(coords, k - 1)] = np.tile(np.arange(1, k), len(coords))
    return rules


def pairs(d, k):
    """Full cross-region donor/receiver product, one of each."""
    donors = one_side(d, k, 0)
    buyers = one_side(d, k, 1)
    a, b = np.nonzero(donors.argmax(axis=1)[:, None] // 2 != buyers.argmax(axis=1)[None, :] // 2)
    return donors[a] + buyers[b]


def common(d, k):
    """Two shared depths with separate thresholds for releases and purchases."""
    a, b = np.indices((k - 1, k - 1)).reshape(2, -1) + 1
    return np.tile(np.column_stack([a, b]), (1, d // 2)).astype(np.int16)


@dataclass
class Scores:
    rules: np.ndarray
    released: np.ndarray
    spent: np.ndarray
    gain: np.ndarray
    expected: np.ndarray
    turnover: np.ndarray
    conservative: np.ndarray
    predicted: np.ndarray

    def size(self):
        return np.count_nonzero(self.rules, axis=1)

    def violation(self, target, transfer=True):
        gap = np.maximum(0.0, target - (self.released - self.spent))
        if transfer:
            # A purchase must be material and funded in BOTH training scenarios.
            floor = np.maximum(MIN_BUY, MIN_SHARE * self.released)
            gap += np.maximum(0.0, floor - self.spent)
            used = self.rules.reshape(len(self.rules), -1, 2).any(axis=2).sum(axis=1)
            gap += (used < 2)[None, :]
        return gap.max(axis=0)

    def merit(self, target, transfer=True, model_only=False):
        gap = self.violation(target, transfer)
        reward = self.predicted if model_only else self.conservative
        # Feasible always beats infeasible. If infeasible, minimize shortfall.
        return np.where(gap <= EPS, reward, -10.0 - gap)

    def record(self, idx, target, transfer=True):
        def column(x):
            return [float(v) for v in x[:, idx]]

        return {
            "choices": self.rules[idx].tolist(),
            "target_pct": target * 100,
            "feasible": bool(self.violation(target, transfer)[idx] <= EPS),
            "released": column(self.released),
            "spent": column(self.spent),
            "gain": column(self.gain),
            "expected": column(self.expected),
            "turnover": column(self.turnover),
            "edits": int(self.size()[idx]),
            "objective": float(self.conservative[idx]),
        }


class Ledger:
    def __init__(self, a, b):
        self.cases = (a, b)
        self.d, self.k = a.gain.shape
        if b.gain.shape != a.gain.shape or self.d % 2 or self.d < 4 or self.k < 2:
            raise ValueError("Bad exchange dimensions")
        # Keep only levels that actually release or spend on both inner scenarios.
        direction = np.where(np.arange(self.d) % 2 == 0, 1.0, -1.0)[:, None]
        enabled = (direction * a.saving > EPS) & (direction * b.saving > EPS)
        self.projection = np.maximum.accumulate(
            np.where(enabled, np.arange(self.k), 0), axis=1
        ).astype(np.int16)
        self.coords = np.arange(self.d)

    def project(self, rules):
        if np.any(rules < 0) or np.any(rules >= self.k):
            raise ValueError("Unknown level")
        return self.projection[self.coords, rules]

    def assess(self, rules):
        if rules.ndim != 2 or rules.shape[1] != self.d:
            raise ValueError("Wrong policy width")
        index = (self.coords, rules)
        rows = []
        for bank in self.cases:
            paid = bank.saving[index]
            released = paid[:, ::2].sum(axis=1)
            spent = -paid[:, 1::2].sum(axis=1)
            observed = bank.gain[index].sum(axis=1)
            predicted = bank.forecast[index].sum(axis=1)
            deviation = np.sqrt(bank.variance[index].sum(axis=1))
            drop = np.maximum(0.0, observed - bank.byfold[index].sum(axis=1).min(axis=1))
            changes = bank.changes[index].sum(axis=1)
            # Shrink high-variance gains toward independent prompt-level estimates.
            conservative = 0.25 * observed + 0.75 * predicted - 0.12 * deviation - 0.05 * drop
            rows.append([released, spent, observed, predicted, changes, conservative])
        released, spent, gain, expected, turnover, adjusted = np.stack(rows, axis=1)
        return Scores(
            rules,
            released,
            spent,
            gain,
            expected,
            turnover,
            adjusted.min(axis=0),
            expected.min(axis=0),
        )

    def candidates(self, rules):
        return self.assess(np.unique(self.project(rules), axis=0))


def sparse_neighborhood(ledger):
    return {
        "single": ledger.candidates(
            np.vstack([np.zeros((1, ledger.d), np.int16), one_side(ledger.d, ledger.k, 0)])
        ),
        "swap": ledger.candidates(pairs(ledger.d, ledger.k)),
        "pool": ledger.candidates(common(ledger.d, ledger.k)),
    }
