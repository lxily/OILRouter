"""Build out-of-fold directed estimates. Only the training partitions enter this cache."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import yaml
from threadpoolctl import threadpool_limits

from granopt.common import LOCAL, OUT, ROOT, digest
from granopt_v5.experiment import train_inputs
from granopt_v6.bank import config as base_config
from granopt_v6.bank import recipes, summarize
from granopt_v7.hybrid import solve
from granopt_v8.prepare import config as old_config
from granopt_v8.prepare import path, save
from granopt_v16.banks import revision
from granopt_v16.models import Learner
from granopt_v16.prepare import CASES, base_path, partitions
from granopt_v16.prepare import config as prior
from granopt_v16.selector import actions, incumbent, options

RUN = OUT / "v17"
SETTINGS = ROOT / "v17.yaml"
CONTROLS = ("guard-115", "guard-110", "guard-120", "pair-100", "v8-control")


def config():
    return {**prior(), **yaml.safe_load(SETTINGS.read_text(encoding="utf8"))}


def evidence_id(seed):
    return sha256((revision(seed) + digest(Path(__file__))).encode()).hexdigest()


def evidence_path(seed, mode, i, case):
    return LOCAL / "v17" / str(seed) / (evidence_id(seed) + f"-{mode}-{i}-{case}.npz")


def anchors(parts, groups, parent, available, first, estimates, menu):
    cfg = prior()["search"]
    table = actions(parts, groups, parent, available, first, estimates, cfg, menu)
    names = options(cfg)
    return table[[names.index(name) for name in CONTROLS]]


def predict(learn, x, z, parts, groups, parent, available, ref, menu):
    first = incumbent(parts, groups, parent, available, ref, menu)
    old = learn.predict(x, z, groups, first)
    controls = anchors(parts, groups, parent, available, first, old, menu)
    # V16's estimates start at V8. Recompute directional terms for changed sources.
    source = controls[0]
    revised = old[2:].copy()
    mask = source != first
    if mask.any():
        revised[:, mask] = learn.pairs.predict(x[mask], z[mask], groups[mask], source[mask])
    return controls, old, revised


def inner(seed, mode, i, case, data, z, parent):
    with np.load(base_path(seed, mode, i, case)) as f:
        ix, groups, parts, fold = (f[k] for k in ("ix", "groups", "parts", "fold"))
    train = data.take(ix)
    if parent is None:
        raw = summarize(train, groups, parts, fold)
        parent = np.asarray(
            solve(raw, seed, -0.25, old_config()["search"], base_config(), methods=("hybrid",))[
                "hybrid"
            ]["choices"]
        )
    menu = recipes()
    controls = np.empty((len(CONTROLS), len(ix)), np.int16)
    old = np.empty((7, *train.y.shape))
    revised = np.empty((5, *train.y.shape))
    for j in np.unique(fold):
        a, b = np.flatnonzero(fold != j), np.flatnonzero(fold == j)
        learn = Learner.fit(train.take(a), z[ix[a]])
        controls[:, b], old[:, b], revised[:, b] = predict(
            learn,
            train.x[b],
            z[ix[b]],
            parts[:, b],
            groups[b],
            parent,
            train.available[b],
            data.ref,
            menu,
        )
    return {
        "ix": ix,
        "groups": groups,
        "parts": parts,
        "fold": fold,
        "parent": parent,
        "controls": controls,
        "old": old,
        "revised": revised,
    }


def outer(seed, mode, i, data, z, ix, parent):
    with np.load(path(seed, mode, i)) as f:
        test, groups, parts = f["ix"], f["groups"], f["parts_metric"]
        if np.isin(test, f["ids_balanced"]).any() or not np.array_equal(
            np.sort(np.r_[test, ix]), np.arange(len(z))
        ):
            raise ValueError("Overlapping training and validation rows")
    learn = Learner.fit(data.take(ix), z[ix])
    controls, old, revised = predict(
        learn,
        data.x[test],
        z[test],
        parts,
        groups,
        parent,
        data.available[test],
        data.ref,
        recipes(),
    )
    return {
        "ix": test,
        "groups": groups,
        "parts": parts,
        "parent": parent,
        "controls": controls,
        "old": old,
        "revised": revised,
    }


def prepare(seed):
    with threadpool_limits(limits=1):
        data, _, z = train_inputs(seed)
        for mode, i in partitions():
            parent = None
            for case in CASES:
                file = evidence_path(seed, mode, i, case)
                if not file.exists():
                    save(file, inner(seed, mode, i, case, data, z, parent))
                with np.load(file) as f:
                    if parent is None:
                        parent, ix = f["parent"], f["ix"]
                    elif not np.array_equal(parent, f["parent"]) or not np.array_equal(ix, f["ix"]):
                        raise ValueError("Unaligned training scenarios")
            file = evidence_path(seed, mode, i, "outer")
            if mode != "full" and not file.exists():
                save(file, outer(seed, mode, i, data, z, ix, parent))
            print("Evidence", seed, mode, i, flush=True)
