"""Training-only cross-fitting. No benchmark test decisions are generated here."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import yaml
from threadpoolctl import threadpool_limits

from granopt.common import LOCAL, OUT, ROOT, digest
from granopt.predictors import folds
from granopt_v5.experiment import train_inputs
from granopt_v6.bank import Bank, feature_id, outer_indices, summarize, train_engine

from .semantics import fit_locals, grouped_folds, infer

RUN = OUT / "v7"
SETTINGS = ROOT / "v7.yaml"
FAMILIES = ("base", "random", "cover")
MODES = ("standard", "topic")


def config():
    return yaml.safe_load(SETTINGS.read_text(encoding="utf-8"))


def revision(seed):
    src = (
        feature_id(seed)
        + str(config()["semantic"])
        + digest(Path(__file__))
        + digest(Path(__file__).with_name("semantics.py"))
    )
    return sha256(src.encode()).hexdigest()


def path(seed, mode, i):
    return LOCAL / "v7" / str(seed) / (revision(seed) + f"-{mode}-{i}.npz")


def train(data, mat, z, cfg, seed):
    gate, heads = train_engine(data, mat, z, seed)
    return gate, heads, fit_locals(data, z, heads, cfg, seed)


def make_banks(data, mat, z, cfg, seed, k):
    groups = np.full(len(z), -1, int)
    fold = groups.copy()
    tables = {name: np.empty((5, len(data.task), data.y.shape[1])) for name in FAMILIES}
    for j, (a, b) in enumerate(folds(data.task, k, seed)):
        engine = train(data.take(a), mat[a], z[a], cfg, seed)
        groups[b], parts, _ = infer(engine, data.x[b], mat[b], z[b])
        fold[b] = j
        for name in FAMILIES:
            tables[name][:, b] = parts[name]
    if min(fold) < 0:
        raise ValueError("Incomplete cross-fit")
    return {name: summarize(data, groups, table, fold) for name, table in tables.items()}


def prepare_one(seed):
    with threadpool_limits(limits=1):
        data, mat, z = train_inputs(seed)
        cfg = config()["semantic"]
        todo = []
        for mode in MODES:
            if all(path(seed, mode, f).exists() for f in range(3)):
                continue
            if mode == "topic":
                indices, blocks = grouped_folds(data, seed, cfg["grouped_max"])
            else:
                indices, blocks = outer_indices(data, seed), np.arange(len(z))
            for i, (a, b) in enumerate(indices):
                if set(blocks[a]) & set(blocks[b]):
                    raise ValueError("Semantic group split across folds")
                todo.append((mode, i, a, b))
        todo.append(("full", 0, np.arange(len(z)), None))
        for mode, i, a, b in todo:
            file = path(seed, mode, i)
            if file.exists():
                continue
            file.parent.mkdir(parents=True, exist_ok=True)
            part = data.take(a)
            banks = make_banks(part, mat[a], z[a], cfg, seed, 5 if b is None else 3)
            state = {k + "_" + n: v for k, bank in banks.items() for n, v in vars(bank).items()}
            if b is not None:
                engine = train(part, mat[a], z[a], cfg, seed)
                groups, parts, support = infer(engine, data.x[b], mat[b], z[b])
                nearest = np.empty(len(b))
                for t in np.unique(data.task):
                    query = data.task[b] == t
                    sub = part.x[part.task == t, :-1]
                    nearest[query] = (data.x[b[query], :-1] @ sub.T).max(axis=1)
                state.update(
                    ix=b, groups=groups, nearest=nearest, anchors=len(engine[2]["cover"].anchors)
                )
                state.update({"support_" + n: v for n, v in support.items()})
                state.update({"parts_" + n: v for n, v in parts.items()})
            tmp = file.with_suffix(".part.npz")
            np.savez(tmp, **state)
            tmp.replace(file)
            print(f"Ready {seed} {mode} {i}", flush=True)


def read_bank(f, name):
    return Bank(*(f[name + "_" + k] for k in Bank.__annotations__))
