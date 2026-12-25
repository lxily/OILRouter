"""Verify fitted inputs and seal the complete policy catalogue before export."""

import numpy as np

from . import __version__
from .config import Catalog
from .pareto import compromise, frontier
from .storage import (
    ARCHIVE_HASH,
    ENCODER,
    ROOT,
    RUN,
    SEEDS,
    SNAPSHOT,
    UPSTREAM,
    digest,
    read_json,
    write_json,
)
from .training.selection import evidence

LOCK = RUN / "frozen.json"
# Deliberately enumerate the public package. Private caches and local files
# outside this list cannot be swept into a submission archive.
FILES = (
    "README.md",
    "pyproject.toml",
    "uv.lock",
    "config.yaml",
    *(
        f"oilrouter/{n}.py"
        for n in (
            "__init__",
            "__main__",
            "answers",
            "assets",
            "benchmark",
            "config",
            "data",
            "features",
            "manifest",
            "pareto",
            "policy",
            "router",
            "storage",
            "submission",
        )
    ),
    *(
        f"oilrouter/model/{n}.py"
        for n in (
            "__init__",
            "agreement",
            "calibration",
            "confidence",
            "experts",
            "prediction",
        )
    ),
    *(
        f"oilrouter/training/{n}.py"
        for n in (
            "__init__",
            "backbone",
            "fit",
            "selection",
            "signals",
        )
    ),
    *(f"tests/test_{n}.py" for n in ("config", "policy", "benchmark", "router", "manifest")),
)


def hashes():
    return {k: digest(ROOT / k) for k in FILES}


def seed_state(cfg, seed):
    folder = RUN / str(seed)
    model, policy = (read_json(folder / f"{name}.json") for name in ("model", "policy"))
    if policy["seed"] != seed or policy["source"] != evidence(seed, model):
        raise ValueError("Stale training results")
    choices = np.asarray(policy["choices"])
    if (
        choices.shape != (len(model["trees"]), len(cfg.rates), 2)
        or choices.dtype.kind != "i"
        or (choices < 0).any()
        or (choices >= [len(cfg.profiles), len(cfg.rates)]).any()
    ):
        raise ValueError("Invalid adaptive choices")
    names = list(cfg.points)
    q, c = ([policy["validation"][name][key] for name in names] for key in ("accuracy", "usd"))
    presets = {k: names[compromise(q, c, w)] for k, w in cfg.spec["preferences"].items()}
    if policy["frontier"] != [names[i] for i in frontier(q, c)] or policy["presets"] != presets:
        raise ValueError("Training preference mismatch")
    return dict(
        **model["source"],
        model=policy["source"]["model"],
        policy=digest(folder / "policy.json"),
        presets=presets,
        training_frontier=len(policy["frontier"]),
    )


def freeze():
    before = hashes()
    cfg = Catalog.load()
    seeds = {str(s): seed_state(cfg, s) for s in SEEDS}
    names = seeds[str(SEEDS[0])]["models"]
    if before != hashes() or any(a["models"] != names for a in seeds.values()):
        raise ValueError("Inconsistent training artifacts")
    write_json(
        LOCK,
        dict(
            router="OILRouter",
            protocol="cascade",
            version=__version__,
            track="Performance-Cost",
            source=before,
            upstream=UPSTREAM,
            data=SNAPSHOT,
            archive_sha256=ARCHIVE_HASH,
            encoder=ENCODER,
            train_ratio=0.7,
            models=names,
            seeds=seeds,
            settings=cfg.spec,
            configurations=cfg.names,
            default=cfg.spec["default"],
            training="OILRouter fits predictors and selects policies independently within each seed's "
            "training split. The full configuration grid is frozen before export.",
        ),
    )
    print("Frozen", len(cfg.names), "configurations for all five seeds", digest(LOCK), flush=True)


def frozen(seeds=SEEDS):
    state = read_json(LOCK)
    cfg = Catalog.load()
    if (
        state["source"] != hashes()
        or state["settings"] != cfg.spec
        or state["configurations"] != cfg.names
        or state["default"] != cfg.spec["default"]
        or set(state["seeds"]) != set(map(str, SEEDS))
    ):
        raise ValueError("Changed source or settings after freeze")
    for seed in seeds:
        if seed not in SEEDS or seed_state(cfg, seed) != state["seeds"][str(seed)]:
            raise ValueError("Changed training artifacts")
    return state
