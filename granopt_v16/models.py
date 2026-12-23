"""Inductive model factors and directional, query-conditional substitution estimates."""

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import Ridge

from granopt.data import reference
from granopt_v6.bank import signals


def centered(values, mask):
    count = mask.sum(axis=1, keepdims=True)
    avg = np.where(mask, values, 0).sum(axis=1, keepdims=True) / np.maximum(count, 1)
    return np.where(mask, values - avg, 0), avg


def normalizer(data):
    rows = np.arange(len(data.task))
    _, g, counts = np.unique(data.task, return_inverse=True, return_counts=True)
    ref = reference(data.available, data.ref)
    bill = data.cost[rows, ref].sum()
    if not bill > 0 or not np.isfinite(bill):
        raise ValueError("Invalid reference bill")
    price = np.where(data.available, data.cost, 0) * (len(counts) * counts[g, None] / bill)
    return g, price


def latent_basis(features, rank):
    """Model-axis SVD from a small Gram matrix. Sign convention stabilizes exports."""
    _, v = np.linalg.eigh(features.T @ features)
    v = v[:, ::-1][:, :rank]
    signs = np.sign(v[np.abs(v).argmax(axis=0), np.arange(v.shape[1])])
    return v * signs


def moments(values, mask):
    return np.where(mask, values, 0).sum(axis=0) / np.maximum(1, mask.sum(axis=0))


@dataclass
class ModelFactors:
    vectors: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    quality: np.ndarray
    expense: np.ndarray
    spread: np.ndarray

    @classmethod
    def fit(cls, data, z, rank=4):
        g, cost = normalizer(data)
        x = signals(data.x, z)
        n, m = cost.shape
        if rank < 1 or len(z) != n:
            raise ValueError("Bad rank or feature rows")
        blocks = []
        training = []
        for group in np.unique(g):
            idx = g == group
            valid = data.available[idx]
            local = x[idx]
            y = np.where(valid, data.y[idx], 0)
            c = cost[idx]
            q0 = moments(y, valid)
            c0 = moments(c, valid)
            disp = np.sqrt(moments((y - q0) ** 2, valid))
            # Relative cost residuals keep very large bills from dominating the common basis.
            relative = np.clip((c - c0) / (c0 + 0.03), -1, 4)
            dq, shared_q = centered(y - q0, valid)
            dc, shared_c = centered(relative, valid)
            observed = valid.any(axis=0, keepdims=True)
            signature = np.stack([q0, 0.08 * np.log1p(c0 / 0.03), disp])
            prior = centered(signature, np.broadcast_to(observed, signature.shape))[0]
            blocks.extend([prior, dq / np.sqrt(len(y)), 0.35 * dc / np.sqrt(len(y))])
            center = local.mean(axis=0)
            scale = np.ones_like(center)
            if z.shape[1]:
                tail = slice(-z.shape[1], None)
                scale[tail] = 0.10 / np.maximum(1e-6, local[:, tail].std(axis=0))
            design = np.clip((local - center) * scale, -1, 1)
            training.append((design, dq, dc, shared_q, shared_c, center, scale, q0, c0, disp))
        vectors = latent_basis(np.vstack(blocks), min(rank, m))
        state = []
        for design, dq, dc, sq, sc, center, scale, q0, c0, disp in training:
            targets = np.column_stack([dq @ vectors, dc @ vectors, sq, sc])
            fit = Ridge(alpha=8.0, fit_intercept=False, solver="cholesky").fit(design, targets)
            state.append((center, scale, fit.coef_.T, q0, c0, disp))
        return cls(vectors, *(np.stack(seq) for seq in zip(*state, strict=True)))

    def predict(self, x, z, groups):
        r = self.vectors.shape[1]
        source = signals(x, z)
        out = np.empty((len(groups), 2 * r + 2))
        for g in np.unique(groups):
            ids = groups == g
            design = np.clip((source[ids] - self.mean[g]) * self.scale[g], -1, 1)
            out[ids] = design @ self.coef[g]
        dq = out[:, :r] @ self.vectors.T + out[:, -2:-1]
        dc = out[:, r : 2 * r] @ self.vectors.T + out[:, -1:]
        c0 = self.expense[groups]
        return np.clip(self.quality[groups] + dq, 0, 1), np.maximum(0, c0 + (c0 + 0.03) * dc)


def keys(x, z, mean, scale):
    extra = np.clip((z - mean) * scale, -0.32, 0.32)
    vectors = np.column_stack([x[:, :-1], extra])
    return vectors / np.maximum(1e-10, np.linalg.norm(vectors, axis=1, keepdims=True))


@dataclass
class Substitution:
    """Local joint empirical distribution. Unobserved edges are excluded, not tied."""

    labels: np.ndarray
    y: np.ndarray
    bill: np.ndarray
    observed: np.ndarray
    memory: np.ndarray
    center: np.ndarray
    scale: np.ndarray
    prior: np.ndarray

    @classmethod
    def fit(cls, data, z):
        groups, cost = normalizer(data)
        center = z.mean(axis=0)
        scale = 0.075 / np.maximum(1e-6, z.std(axis=0))
        y = np.where(data.available, data.y, 0.0)
        prior = []
        for g in np.unique(groups):
            ids = groups == g
            v = data.available[ids]
            paired = v[:, :, None] & v[:, None, :]
            diff = y[ids, :, None] - y[ids, None, :]
            savings = cost[ids, :, None] - cost[ids, None, :]
            n = paired.sum(axis=0)
            vals = []
            for target in (diff > 0, np.maximum(diff, 0), np.maximum(-diff, 0), savings):
                vals.append(np.where(paired, target, 0.0).sum(axis=0) / np.maximum(1, n))
            prior.append(np.stack([*vals, n > 0], axis=-1))
        return cls(
            groups,
            y,
            cost,
            data.available,
            keys(data.x, z, center, scale),
            center,
            scale,
            np.stack(prior),
        )

    def predict(self, x, z, groups, anchor):
        """For each anchor i return P(i beats j), E[(yi-yj)+], E[(yj-yi)+], E[ci-cj], support."""
        query = keys(x, z, self.center, self.scale)
        out = np.empty((len(groups), self.y.shape[1], 5))
        for g in np.unique(groups):
            pool = np.flatnonzero(self.labels == g)
            ids = np.flatnonzero(groups == g)
            k = min(40, len(pool))
            if k == 0:
                raise ValueError("Unknown region")
            for start in range(0, len(ids), 384):
                ix = ids[start : start + 384]
                sim = query[ix] @ self.memory[pool].T
                # Stable order for duplicate prompts and deterministic batch processing.
                pos = np.argsort(-sim, axis=1, kind="stable")[:, :k]
                neighbors = pool[pos]
                value = np.take_along_axis(sim, pos, axis=1)
                a = anchor[ix][:, None]
                valid = self.observed[neighbors] & self.observed[neighbors, a][:, :, None]
                weight = np.exp((value - value[:, :1]) / 0.085)[:, :, None] * valid
                mass = weight.sum(axis=1)
                diff = self.y[neighbors, a][:, :, None] - self.y[neighbors]
                save = self.bill[neighbors, a][:, :, None] - self.bill[neighbors]
                prior = self.prior[g, anchor[ix]]
                strength = 22.0
                for j, target in enumerate(
                    (diff > 0, np.maximum(diff, 0), np.maximum(-diff, 0), save)
                ):
                    out[ix, :, j] = ((target * weight).sum(axis=1) + strength * prior[:, :, j]) / (
                        mass + strength
                    )
                out[ix, :, 4] = prior[:, :, 4]
        return out.transpose(2, 0, 1)


@dataclass
class Learner:
    factors: ModelFactors
    pairs: Substitution

    @classmethod
    def fit(cls, data, z):
        return cls(ModelFactors.fit(data, z), Substitution.fit(data, z))

    def predict(self, x, z, groups, anchor):
        q, c = self.factors.predict(x, z, groups)
        return np.stack([q, c, *self.pairs.predict(x, z, groups, anchor)])

    def arrays(self):
        return {
            prefix + k: v
            for prefix, model in (("mf_", self.factors), ("pair_", self.pairs))
            for k, v in vars(model).items()
        }

    @classmethod
    def load(cls, raw):
        return cls(
            *(
                kind(*(raw[prefix + k] for k in kind.__annotations__))
                for prefix, kind in (("mf_", ModelFactors), ("pair_", Substitution))
            )
        )
