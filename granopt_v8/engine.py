"""A prompt-only map to semantic and predicted model-advantage features."""

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import Ridge

from granopt_v6.bank import train_engine
from granopt_v7.semantics import Local, residuals

from .facility import Profile, crossfit, locate, similarity


def kernel(x, anchors, profile, anchor_profile, cfg):
    sim = np.clip(x[:, :-1] @ anchors.T, 0, 1)
    cap = similarity(profile, anchor_profile)
    phi = np.power(sim, cfg["power"]) * (0.2 + 0.8 * cap) + cfg["transfer_strength"] * np.power(
        cap, cfg["power"]
    )
    phi /= np.maximum(1e-8, np.linalg.norm(phi, axis=1, keepdims=True))
    return phi, sim.max(axis=1), cap.max(axis=1)


@dataclass
class Engine:
    gate: object
    heads: object
    profile: Profile
    locals: dict
    anchor_profile: np.ndarray
    coef: np.ndarray
    cfg: dict

    def infer(self, x, mat, z):
        groups = self.gate.assign(mat)
        base = self.heads.predict_parts(x, z, groups)
        parts, support = {}, {}
        for name, model in self.locals.items():
            parts[name], support[name] = model.apply(base, x)
        phi, sem, cap = kernel(
            x,
            self.locals["balanced"].anchors,
            self.profile.predict(x, z),
            self.anchor_profile,
            self.cfg,
        )
        h = np.clip((np.maximum(sem, 0.5 * cap) - self.cfg["cosine"] + 0.25) / 0.40, 0, 1)
        dq, dc = np.split((phi @ self.coef) * h[:, None], 2, axis=1)
        parts["metric"] = base.copy()
        parts["metric"][3] += dq
        parts["metric"][4] += dc
        return groups, parts, support

    def arrays(self):
        result = {
            "gate_coef": self.gate.coef,
            "intercept": self.gate.intercept,
            "anchor_profile": self.anchor_profile,
            "metric_coef": self.coef,
        }
        for prefix, model in [
            ("head", self.heads),
            ("profile", self.profile),
            *self.locals.items(),
        ]:
            result.update({prefix + "_" + name: a for name, a in vars(model).items()})
        return result

    @classmethod
    def load(cls, w, cfg):
        from granopt_v5.context import Gate
        from granopt_v6.bank import Heads

        def load(prefix, kind):
            return kind(*(w[prefix + "_" + k] for k in kind.__annotations__))

        return cls(
            Gate(w["gate_coef"], w["intercept"]),
            load("head", Heads),
            load("profile", Profile),
            {k: load(k, Local) for k in ("cover", "adaptive", "joint", "balanced")},
            w["anchor_profile"],
            w["metric_coef"],
            cfg,
        )


def train(data, mat, z, cfg, seed):
    gate, heads = train_engine(data, mat, z, seed)
    reg, profiles = crossfit(data, z, seed, cfg)
    ids = locate(data.x[:, :-1], data.task, profiles, seed, cfg)
    target = residuals(data, z, heads)
    models = {k: Local.fit(data.x, v, target, cfg) for k, v in ids.items()}
    selected = profiles[ids["balanced"]]
    phi, _, _ = kernel(data.x, models["balanced"].anchors, profiles, selected, cfg)
    fit = Ridge(alpha=cfg["ridge"], fit_intercept=False, solver="cholesky").fit(phi, target)
    return Engine(gate, heads, reg, models, selected, fit.coef_.T, cfg), ids, profiles
