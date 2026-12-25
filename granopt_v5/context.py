"""Inductive partitions from prompt features. The exported gate takes no benchmark keys."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC

from granopt.common import DATA, LOCAL, digest, read_json, write_json


def text_features(texts):
    # Bounded prefix and suffix. Hashing has no corpus-dependent vocabulary or IDF.
    bounded = [s if len(s) <= 1100 else s[:550] + " " + s[-550:] for s in texts]
    opts = {"binary": True, "lowercase": True, "alternate_sign": False, "dtype": np.float32}
    words = HashingVectorizer(
        n_features=32768, token_pattern=r"(?u)\w+|[^\w\s]|\n", ngram_range=(1, 2), **opts
    ).transform(bounded)
    chars = HashingVectorizer(n_features=16384, analyzer="char", ngram_range=(3, 4), **opts)
    edges = chars.transform(t if len(t) <= 256 else t[:128] + " " + t[-128:] for t in bounded)

    def descriptors(s):
        n = max(len(s), 1)
        return [
            s.count("\n") / n,
            s.count(" ") / n,
            sum(c.isdigit() for c in s) / n,
            sum(c in "\\{}$^=+-/" for c in s) / n,
            sum(c.isupper() for c in s) / n,
            sum(not c.isascii() for c in s) / n,
            len(set(s)) / np.sqrt(n),
        ]

    return sparse.hstack([words, 0.85 * edges], format="csr"), np.asarray(
        [descriptors(s) for s in bounded], dtype=np.float32
    )


def cache():
    root = LOCAL / "v5"
    root.mkdir(exist_ok=True)
    spec = {"source": digest(Path(__file__)), "prompts": digest(DATA / "prompts.json")}
    stamp, a, b = root / "descriptor.json", root / "words.npz", root / "numbers.npy"
    if not (
        stamp.exists()
        and a.exists()
        and b.exists()
        and read_json(stamp) == {**spec, "words": digest(a), "numbers": digest(b)}
    ):
        w, u = text_features(read_json(DATA / "prompts.json"))
        sparse.save_npz(a, w, compressed=False)
        np.save(b, u)
        write_json(stamp, {**spec, "words": digest(a), "numbers": digest(b)})
    return a, b


def design(x, words, style):
    # Per-row scaling only. No fitting to other rows in an inference batch.
    gate = sparse.hstack([words, 0.7 * x[:, :-1], x[:, -1:] / 12], format="csr")
    signals = np.column_stack((x[:, -1], style))
    return normalize(gate, copy=False), signals


def load_inputs(x, indices):
    root = LOCAL / "v5"
    w = sparse.load_npz(root / "words.npz")[indices]
    u = np.load(root / "numbers.npy")[indices]
    return design(x, w, u)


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

    def save(self, path):
        np.savez(path, coef=self.coef, intercept=self.intercept)

    @classmethod
    def load(cls, path):
        with np.load(path) as data:
            return cls(data["coef"], data["intercept"])
