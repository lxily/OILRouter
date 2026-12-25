"""Inductive region prediction and two-sided, multi-output kernel regression."""

from dataclasses import dataclass

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist, squareform
from scipy.stats import rankdata
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC

from ..features import design
from ..storage import SIZE


@dataclass
class Gate:
    coef: np.ndarray
    intercept: np.ndarray

    @classmethod
    def fit(cls, matrix, labels, seed):
        # Supervised auxiliary task on training labels only. Discard the names after fitting.
        classes, y = np.unique(labels, return_inverse=True)
        if len(classes) < 2:
            raise ValueError("Need at least two training classes")
        fitted = LinearSVC(C=6.0, dual=True, random_state=seed, tol=1e-4).fit(matrix, y)
        coef, bias = fitted.coef_, fitted.intercept_
        if len(classes) == 2:
            coef, bias = np.vstack((-coef, coef)), np.r_[-bias, bias]
        return cls(coef, bias)

    def assign(self, matrix):
        return (matrix @ self.coef.T + self.intercept).argmax(axis=1)


@dataclass
class Features:
    x: np.ndarray
    words: object
    style: np.ndarray
    gate: object

    @classmethod
    def make(cls, x, words, descriptors):
        gate, z = design(x, words, descriptors)
        # Dimensionless differences in length and character densities.
        z = z * np.array([1, 8, 8, 8, 8, 8, 4, 0.5])
        return cls(x[:, :-1], normalize(words), z, gate)

    def take(self, ix):
        return Features(self.x[ix], self.words[ix], self.style[ix], self.gate[ix])


def kernel(a, b):
    # Equal-weight semantic, lexical, format and interaction features.
    s = a.x @ b.x.T
    lex = (a.words @ b.words.T).toarray()
    form = np.exp(-0.5 * cdist(a.style, b.style, "sqeuclidean")).astype(np.float32)
    return (s + lex + 0.5 * (s * s + form) + 0.5 * (s + lex) * form).astype(np.float32)


class Blocks:
    """Memoize only per-pair similarities. Fold-specific centering is done in fit()."""

    def __init__(self, x, groups):
        self.x, self.groups = x, groups
        self.slots = np.empty(len(groups), int)
        self.k = {}
        for g in np.unique(groups):
            ix = np.flatnonzero(groups == g)
            self.slots[ix] = np.arange(len(ix))
            subset = x.take(ix)
            self.k[g] = kernel(subset, subset)

    def get(self, g, a, b):
        if not (self.groups[b] == g).all():
            raise ValueError("Support outside training region")
        same = self.groups[a] == g
        # A misclassified validation row has no slot in the predicted block.
        local = np.where(same, self.slots[a], 0)
        block = self.k[g][np.ix_(local, self.slots[b])]
        if not same.all():
            block[~same] = kernel(self.x.take(a[~same]), self.x.take(b))
        return block


def pair_strength(y, mask):
    """For each model pair, rank the requests by observed replacement advantage."""
    n, m = y.shape
    i, j = np.triu_indices(m, 1)
    ok = mask[:, i] & mask[:, j]
    delta = y[:, i] - y[:, j]
    rank = rankdata(np.where(ok, delta, np.nan), axis=0, nan_policy="omit")
    total = ok.sum(0)
    rank = np.where(ok, (2 * rank - total - 1) / np.maximum(total - 1, 1), 0.0)
    # Signed mean over comparable opponents. Tied outcomes share the same rank.
    pairs = np.zeros((n, m, m))
    pairs[:, i, j], pairs[:, j, i] = rank, -rank
    return pairs.sum(2) / np.maximum(mask.sum(1, keepdims=True) - 1, 1)


def contexts(gram, centered, observed):
    """Learn context specialists from recurring prompt clusters in the fit fold."""
    n = len(gram)
    if n < 3:
        labels = np.zeros(n, int)
    else:
        # Average linkage in the same kernel space as the expert predictors.
        diag = np.diag(gram)
        dist = np.sqrt(np.maximum(diag[:, None] + diag[None, :] - 2 * gram, 0.0))
        tree = linkage(squareform(dist, checks=False), method="average")
        labels = fcluster(tree, round(np.sqrt(n)), criterion="maxclust") - 1
    membership = np.eye(int(labels.max()) + 1)[labels]
    weights = membership / membership.sum(0)
    offset = 0.5 * ((gram @ weights) * weights).sum(0)
    # Condition on the local sample count separately for each available model.
    shifts = (membership.T @ centered) / (membership.T @ observed + 4.0)
    return weights, offset, shifts


@dataclass
class Expert:
    rows: np.ndarray
    counts: np.ndarray
    prior: np.ndarray
    alpha: np.ndarray
    offset: np.ndarray
    residuals: np.ndarray
    centers: np.ndarray
    penalty: np.ndarray
    shifts: np.ndarray

    @classmethod
    def fit(cls, d, rows, gram, scale, ridge):
        ok = d.available[rows]
        y, price = d.y[rows], d.cost[rows] * scale
        rank = pair_strength(y, ok)
        counts = ok.sum(0)
        observed = np.tile(ok, (1, 3))
        target = np.column_stack((y, price, rank))
        mean = np.where(observed, target, 0.0).sum(0) / np.tile(counts.clip(1), 3)
        centered = np.where(observed, target - mean, 0.0)
        # Ridge with a free intercept, sharing one Cholesky factor across all outputs.
        a = np.array(gram, dtype=float, order="F")
        center = a.mean(0)
        a -= center[:, None]
        a -= center[None, :]
        a += center.mean()
        a.flat[:: len(rows) + 1] += ridge
        weights = cho_solve(
            cho_factor(a, overwrite_a=True, check_finite=False), centered, check_finite=False
        )
        weights -= weights.mean(0)
        return cls(
            rows,
            counts,
            mean,
            weights,
            mean - center @ weights,
            centered,
            *contexts(gram, centered, observed),
        )

    def predict(self, sim):
        pred = sim.astype(float) @ self.alpha + self.offset
        # Local specialist correction, with one equivalent observation at the prior.
        k = min(len(self.rows), max(2, round(np.sqrt(len(self.rows)))))
        cut = np.partition(sim, -k, axis=1)[:, -k, None]
        w = np.exp(4 * (sim - sim.max(1, keepdims=True))) * (sim >= cut)
        local = self.prior + (w @ self.residuals) / (1.0 + w.sum(1, keepdims=True))
        group = (sim @ self.centers - self.penalty).argmax(1)
        return pred, local, self.prior + self.shifts[group]


@dataclass
class Model:
    gate: Gate
    experts: list

    @classmethod
    def fit(cls, data, blocks, ix, seed, ridge):
        gate = Gate.fit(blocks.x.gate[ix], data.task[ix], seed)
        experts = []
        for g in range(len(blocks.k)):
            rows = ix[blocks.groups[ix] == g]
            if not len(rows):
                raise ValueError("Empty training region")
            # Converts dollars per request to the same units as macro quality.
            scale = len(blocks.k) * SIZE * len(rows) / (100 * len(ix))
            experts.append(Expert.fit(data, rows, blocks.get(g, rows, rows), scale, ridge))
        return cls(gate, experts)

    def save(self, path):
        arrays = {f"{i}_{k}": v for i, e in enumerate(self.experts) for k, v in vars(e).items()}
        np.savez(path, coef=self.gate.coef, bias=self.gate.intercept, n=len(self.experts), **arrays)

    @classmethod
    def load(cls, path):
        with np.load(path) as f:
            gate = Gate(f["coef"], f["bias"])
            experts = [
                Expert(*(f[f"{i}_{k}"] for k in Expert.__annotations__)) for i in range(int(f["n"]))
            ]
        return cls(gate, experts)
