"""Learn price-sensitive routing rules and evaluate them strictly out of fold."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import yaml
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from granopt.common import LOCAL, OUT, ROOT, digest
from granopt.data import task_weights
from granopt.predictors import actions, folds
from granopt_v5.context import Gate
from granopt_v5.experiment import revision, train_inputs

RUN = OUT / "v6"
SETTINGS = ROOT / "v6.yaml"
OUTER = 3


def config():
    return yaml.safe_load(SETTINGS.read_text(encoding="utf-8"))


def axes():
    c = config()
    return [np.asarray(c[k], float) for k in ("prices", "risks", "contexts")]


def recipes():
    return np.stack(np.meshgrid(*axes(), indexing="ij"), axis=-1).reshape(-1, 3)


def feature_id(seed):
    text = revision(seed) + digest(Path(__file__)) + str([x.tolist() for x in axes()])
    return sha256(text.encode()).hexdigest()


def outer_indices(data, seed):
    return list(folds(data.task, OUTER, seed + 31415))


def signals(x, z):
    return np.column_stack([x[:, :-1], z]).astype(np.float64)


@dataclass
class Heads:
    """Per-region conditional score and cost, with a paired uncertainty penalty."""

    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    quality: np.ndarray
    dollars: np.ndarray
    uncertainty: np.ndarray

    @classmethod
    def fit(cls, train, z):
        obs = actions(train.available, train.ref)
        score = np.take_along_axis(train.y, obs, axis=1)
        bill = np.take_along_axis(train.cost, obs, axis=1)
        total = bill[:, train.ref].sum()
        if total <= 0:
            raise ValueError("Non-positive reference cost")
        names, labels = np.unique(train.task, return_inverse=True)
        features = signals(train.x, z)
        state = []
        for k in range(len(names)):
            rows = labels == k
            xx = features[rows]
            mean = xx.mean(axis=0)
            scale = np.ones(len(mean))
            scale[-z.shape[1] :] = 0.09 / np.maximum(1e-6, xx[:, -z.shape[1] :].std(axis=0))
            zz = np.clip((xx - mean) * scale, -1, 1)
            y = score[rows]
            c = bill[rows] * (len(names) * len(xx) / total)
            paired = y - y[:, train.ref, None]
            se = paired.std(axis=0, ddof=1) / np.sqrt(len(y))
            target = np.column_stack((y, c))
            model = Ridge(alpha=9, fit_intercept=False, solver="cholesky").fit(
                zz, target - target.mean(axis=0)
            )
            state.append((mean, scale, model.coef_.T, y.mean(axis=0), c.mean(axis=0), se))
        return cls(*(np.stack(v) for v in zip(*state)))

    def predict_parts(self, x, z, groups):
        source = signals(x, z)
        latent = np.empty((len(source), self.coef.shape[-1]))
        for g in np.unique(groups):
            ids = groups == g
            latent[ids] = (
                np.clip((source[ids] - self.mean[g]) * self.scale[g], -1, 1) @ self.coef[g]
            )
        dq, dc = np.split(latent, 2, axis=1)
        return np.stack(
            (self.quality[groups], self.dollars[groups], self.uncertainty[groups], dq, dc)
        )


def decide(parts, available, price, risk, context):
    # Works for a single rule or an array of per-row parameters.
    mu, base, se, dq, dc = parts
    quality = np.clip(mu + context * dq, 0, 1) - risk * se
    cost = np.maximum(0.0, base + context * dc)
    return np.where(available, quality - price * cost, -np.inf).argmax(axis=-1)


def decisions_for_grid(parts, available):
    # Keep the memory bound independent of the full parameter grid.
    pp, rr, cc = axes()
    n = len(available)
    out = np.empty((len(pp), len(rr), len(cc), n), np.int16)
    mu, base, se, dq, dc = parts
    for k, a in enumerate(cc):
        q = np.clip(mu + a * dq, 0, 1)
        c = np.maximum(0, base + a * dc)
        for j, r in enumerate(rr):
            quality = np.where(available, q - r * se, -np.inf)
            for i, p in enumerate(pp):
                out[i, j, k] = (quality - p * c).argmax(axis=-1)
    return out.reshape(-1, n)


@dataclass
class Bank:
    gain: np.ndarray
    cost: np.ndarray
    variance: np.ndarray
    fold_gain: np.ndarray
    reference: float
    bill: float

    def save(self, path):
        np.savez(path, **vars(self))

    @classmethod
    def load(cls, path):
        with np.load(path) as f:
            return cls(*(f[n] for n in cls.__annotations__))


def summarize(data, groups, parts, fold_id):
    ref = actions(data.available, data.ref)[:, data.ref]
    ref_y = data.y[np.arange(len(ref)), ref]
    weights = task_weights(data.task)
    bill = data.cost[np.arange(len(ref)), ref].sum()
    n = len(np.unique(data.task))
    m = len(recipes())
    gain, cost, var = np.zeros((3, n, m + 1))
    fold_gain = np.zeros((n, m + 1, len(np.unique(fold_id))))
    # Last slot is the always feasible reference, including eligibility fallback.
    for group in range(n):
        ix = np.flatnonzero(groups == group)
        if not len(ix):
            raise ValueError("Empty predicted region")
        chosen = decisions_for_grid(parts[:, ix], data.available[ix])
        chosen = np.vstack([chosen, ref[ix]])
        raw = data.y[ix, chosen] - ref_y[ix]
        prices = data.cost[ix, chosen]
        if not np.isfinite(prices).all() or not np.isfinite(raw).all():
            raise ValueError("Unknown training outcome")
        delta = weights[ix] * raw
        gain[group] = delta.sum(axis=1)
        cost[group] = prices.sum(axis=1) / bill
        var[group] = np.square(delta).sum(axis=1)
        for fold in range(fold_gain.shape[-1]):
            fold_gain[group, :, fold] = (
                delta[:, fold_id[ix] == fold].sum(axis=1) * fold_gain.shape[-1]
            )
    return Bank(gain, cost, var, fold_gain, float(weights @ ref_y), float(bill))


def build(data, mat, z, seed, splits):
    groups = np.full(len(z), -1, int)
    fold_id = groups.copy()
    parts = np.empty((5, len(z), data.y.shape[1]))
    for i, (a, b) in enumerate(folds(data.task, splits, seed)):
        gate = Gate.fit(mat[a], data.task[a], seed)
        heads = Heads.fit(data.take(a), z[a])
        groups[b] = gate.assign(mat[b])
        fold_id[b] = i
        parts[:, b] = heads.predict_parts(data.x[b], z[b], groups[b])
    if (groups < 0).any():
        raise ValueError("Missing OOF groups")
    return summarize(data, groups, parts, fold_id)


def cached(seed, fold):
    return LOCAL / "v6" / str(seed) / (feature_id(seed) + f"-{fold}.npz")


def prepare(seed):
    with threadpool_limits(limits=1):
        data, mat, z = train_inputs(seed)
        for fold, (a, _) in enumerate(outer_indices(data, seed) + [(np.arange(len(z)), None)]):
            path = cached(seed, fold)
            if not path.exists():
                path.parent.mkdir(exist_ok=True, parents=True)
                bank = build(data.take(a), mat[a], z[a], seed, 5 if fold == OUTER else 3)
                tmp = path.with_suffix(".part.npz")
                bank.save(tmp)
                tmp.replace(path)
            print(f"Prepared {seed} partition {fold}", flush=True)


def train_engine(data, mat, z, seed):
    return Gate.fit(mat, data.task, seed), Heads.fit(data, z)


def route(engine, x, mat, z, available, policies, ref):
    """This path has no labels, names of datasets, indices or benchmark scores."""
    gate, heads = engine
    groups = gate.assign(mat)
    parts = heads.predict_parts(x, z, groups)
    params = recipes()
    fallback = actions(available, ref)[:, ref]
    for tag, policy in policies.items():
        ids = np.asarray(policy)[groups]
        if ids.min() < 0 or ids.max() > len(params):
            raise ValueError("Invalid rule id")
        p, r, a = params[np.minimum(ids, len(params) - 1)].T
        pred = decide(parts, available, p[:, None], r[:, None], a[:, None])
        yield tag, np.where(ids == len(params), fallback, pred)
