"""Verify fitted inputs and seal the complete policy catalogue before export."""

import numpy as np

from . import __version__
from .config import Catalog, Search
from .pareto import frontier, training_choices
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
from .training.learning import select_prices
from .training.selection import evidence

LOCK = RUN / "frozen.json"
TEAM = "Office Intelligence Lab（HUAWEI）"
# Deliberately enumerate the public package. Private caches and local files
# outside this list cannot be swept into a submission archive.
FILES = (
    "README.md",
    "pyproject.toml",
    "uv.lock",
    "config.yaml",
    "frontier.yaml",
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
            "paid",
            "pareto",
            "policy",
            "router",
            "search",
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
            "feedback",
            "matching",
            "prediction",
            "ranking",
        )
    ),
    *(
        f"oilrouter/training/{n}.py"
        for n in (
            "__init__",
            "backbone",
            "fit",
            "learning",
            "matching",
            "search",
            "selection",
            "signals",
        )
    ),
    *(
        f"tests/test_{n}.py"
        for n in (
            "config",
            "policy",
            "benchmark",
            "router",
            "manifest",
            "search",
            "matching",
            "learning",
        )
    ),
)


def hashes():
    return {k: digest(ROOT / k) for k in FILES}


def verify_frontier(cfg, model, policy):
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
    presets = training_choices(cfg, policy["validation"])
    if policy["frontier"] != [names[i] for i in frontier(q, c)] or policy["presets"] != presets:
        raise ValueError("Training preference mismatch")


def learned_state(cfg, policy, count):
    fitted = policy["learned"]
    profile = Search(**fitted["profile"])
    rates = np.asarray(fitted["rates"])
    records = fitted["calibration"]
    if (
        rates.shape != (count**2 + 1,)
        or rates[0] != 0
        or not np.isfinite(rates).all()
        or (np.diff(rates) <= 0).any()
        or len(records) != len(rates)
        or profile.calls > count
        or fitted["selected"] != select_prices(records)
    ):
        raise ValueError("Invalid learned pricing policy")
    return dict(
        profile=fitted["profile"],
        rates={k: float(rates[i]) for k, i in cfg.learned_indices(fitted).items()},
        selected={k: records[i] for k, i in fitted["selected"].items()},
    )


def seed_state(cfg, seed):
    folder = RUN / str(seed)
    model, policy = (read_json(folder / f"{name}.json") for name in ("model", "policy"))
    if policy["seed"] != seed or policy["source"] != evidence(seed, model):
        raise ValueError("Stale training results")
    if cfg.profiles:
        verify_frontier(cfg, model, policy)
    if ("learned" in policy) != ("learned" in cfg.spec):
        raise ValueError("Missing or stale learned search")
    learned = (
        learned_state(cfg, policy, len(model["source"]["models"])) if cfg.learned_names else None
    )
    return dict(
        **model["source"],
        model=policy["source"]["model"],
        policy=digest(folder / "policy.json"),
        presets=policy["presets"],
        learned=learned,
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
            team=TEAM,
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
        state.get("team") != TEAM
        or state["source"] != hashes()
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
