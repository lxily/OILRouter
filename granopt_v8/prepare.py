"""All fitting is isolated by benchmark seed and by outer/inner training partition."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import yaml
from threadpoolctl import threadpool_limits

from granopt.common import LOCAL, OUT, ROOT, digest
from granopt.predictors import folds
from granopt_v5.experiment import train_inputs
from granopt_v6.bank import feature_id, outer_indices, summarize
from granopt_v7.prepare import config as previous_config
from granopt_v7.semantics import grouped_folds

from .engine import train
from .facility import similarity

RUN = OUT / "v8"
SETTINGS = ROOT / "v8.yaml"
FAMILIES = ("cover", "adaptive", "joint", "balanced", "metric")
MODES = ("standard", "topic")


def config():
    cfg = yaml.safe_load(SETTINGS.read_text(encoding="utf-8"))
    cfg["semantic"] = {**previous_config()["semantic"], **cfg["facility"]}
    return cfg


def revision(seed):
    files = [
        Path(__file__),
        Path(__file__).with_name("facility.py"),
        Path(__file__).with_name("engine.py"),
        ROOT / "granopt_v7/semantics.py",
        ROOT / "granopt_v7/prepare.py",
    ]
    src = feature_id(seed) + str(config()["semantic"]) + "".join(digest(f) for f in files)
    return sha256(src.encode()).hexdigest()


def path(seed, mode, i, kind="outer"):
    return LOCAL / "v8" / str(seed) / (revision(seed) + f"-{mode}-{i}-{kind}.npz")


def save(file, arrays):
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_suffix(".part.npz")
    np.savez(tmp, **arrays)
    tmp.replace(file)


def outer(seed):
    with threadpool_limits(limits=1):
        data, mat, z = train_inputs(seed)
        cfg = config()["semantic"]
        for mode in MODES:
            if all(path(seed, mode, i).exists() for i in range(3)):
                continue
            splits = (
                outer_indices(data, seed)
                if mode == "standard"
                else grouped_folds(data, seed, cfg["grouped_max"])[0]
            )
            for i, (a, b) in enumerate(splits):
                file = path(seed, mode, i)
                if file.exists():
                    continue
                part = data.take(a)
                model, ids, train_profile = train(part, mat[a], z[a], cfg, seed)
                group, parts, support = model.infer(data.x[b], mat[b], z[b])
                pred = model.profile.predict(data.x[b], z[b])
                arrays = {"ix": b, "groups": group}
                for name, values in parts.items():
                    arrays["parts_" + name] = values
                for name, selected in ids.items():
                    if (
                        len(np.unique(selected)) != len(ids["cover"])
                        or np.isin(a[selected], b).any()
                    ):
                        raise ValueError("Held-out exemplar")
                    arrays["ids_" + name] = a[selected]
                    arrays["support_" + name] = support[name]
                    arrays["profile_" + name] = similarity(pred, train_profile[selected]).max(
                        axis=1
                    )
                save(file, arrays)
            print(f"Validation predictions {seed} {mode}", flush=True)


def build(data, mat, z, cfg, seed, k, scenario):
    splits = (
        folds(data.task, k, seed)
        if scenario == "random"
        else grouped_folds(data, seed + 5503, cfg["grouped_max"], k)[0]
    )
    groups = np.full(len(z), -1, int)
    fold = groups.copy()
    parts = {name: np.empty((5, len(z), data.y.shape[1])) for name in FAMILIES}
    for j, (a, b) in enumerate(splits):
        engine, _, _ = train(data.take(a), mat[a], z[a], cfg, seed)
        groups[b], pred, _ = engine.infer(data.x[b], mat[b], z[b])
        fold[b] = j
        for name, values in parts.items():
            values[:, b] = pred[name]
    if min(fold) < 0:
        raise ValueError("Missing inner fold")
    banks = {name: summarize(data, groups, values, fold) for name, values in parts.items()}
    return {key + "_" + n: v for key, bank in banks.items() for n, v in vars(bank).items()}


def banks(seed):
    with threadpool_limits(limits=1):
        data, mat, z = train_inputs(seed)
        cfg = config()["semantic"]
        for mode, i in [(m, j) for m in MODES for j in range(3)] + [("full", 0)]:
            rows = np.arange(len(z))
            if mode != "full":
                with np.load(path(seed, mode, i)) as f:
                    rows = np.setdiff1d(rows, f["ix"])
            for scenario in ("random", "blocked"):
                file = path(seed, mode, i, scenario)
                if not file.exists():
                    save(
                        file,
                        build(
                            data.take(rows),
                            mat[rows],
                            z[rows],
                            cfg,
                            seed,
                            5 if mode == "full" else 3,
                            scenario,
                        ),
                    )
            print(f"Banks {seed} {mode} {i}", flush=True)
