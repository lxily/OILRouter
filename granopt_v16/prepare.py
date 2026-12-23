"""Cache V8 metric predictions on training folds. Never opens test inputs."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import yaml
from threadpoolctl import threadpool_limits

from granopt.common import LOCAL, OUT, ROOT, digest
from granopt.predictors import folds
from granopt_v5.experiment import train_inputs
from granopt_v7.semantics import grouped_folds
from granopt_v8.engine import train
from granopt_v8.prepare import MODES, path, revision, save
from granopt_v8.prepare import config as prior

RUN = OUT / "v16"
SETTINGS = ROOT / "v16.yaml"
CASES = ("random", "blocked")


def config():
    return {**prior(), **yaml.safe_load(SETTINGS.read_text(encoding="utf8"))}


def partitions():
    return [("full", 0)] + [(mode, i) for mode in MODES for i in range(3)]


def base_revision(seed):
    return sha256(
        (revision(seed) + digest(Path(__file__)) + digest(ROOT / "granopt_v6/bank.py")).encode()
    ).hexdigest()


def base_path(seed, mode, i, case):
    return LOCAL / "v16" / str(seed) / (base_revision(seed) + f"-{mode}-{i}-{case}.npz")


def build(seed, data, mat, z, ix, scenario, full):
    cfg = prior()["semantic"]
    k = 5 if full else 3
    sets = (
        folds(data.task, k, seed)
        if scenario == "random"
        else grouped_folds(data, seed + 5503, cfg["grouped_max"], k)[0]
    )
    groups = np.full(len(ix), -1, int)
    fold = groups.copy()
    parts = np.empty((5, *data.available.shape))
    for j, (a, b) in enumerate(sets):
        if np.intersect1d(a, b).size or (fold[b] >= 0).any():
            raise ValueError("Overlapping training folds")
        predictor, _, _ = train(data.take(a), mat[a], z[a], cfg, seed)
        groups[b], values, _ = predictor.infer(data.x[b], mat[b], z[b])
        parts[:, b] = values["metric"]
        fold[b] = j
    if (fold < 0).any() or not np.isfinite(parts).all():
        raise ValueError("Incomplete training predictions")
    return {"ix": ix, "groups": groups, "parts": parts, "fold": fold}


def base(seed):
    with threadpool_limits(limits=1):
        data, mat, z = train_inputs(seed)
        for mode, i in partitions():
            ix = np.arange(len(z))
            if mode != "full":
                with np.load(path(seed, mode, i)) as f:
                    ix = np.setdiff1d(ix, f["ix"])
            for scenario in CASES:
                file = base_path(seed, mode, i, scenario)
                if not file.exists():
                    save(
                        file,
                        build(seed, data.take(ix), mat[ix], z[ix], ix, scenario, mode == "full"),
                    )
            print("Base", seed, mode, i, flush=True)
