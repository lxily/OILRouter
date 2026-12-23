"""Optimize and validate V20 exclusively on each seed's training partition."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import yaml
from threadpoolctl import threadpool_limits

from granopt.common import OUT, ROOT, digest, read_json, write_json
from granopt.data import reference, task_weights
from granopt.experiments import load_training
from granopt_v8.prepare import MODES
from granopt_v16.prepare import CASES
from granopt_v17.prepare import CONTROLS, evidence_path
from granopt_v17.study import route
from granopt_v19.ledger import build as old_book
from granopt_v19.search import sweep
from granopt_v19.study import ANCHOR, OLD, calibration, evidence, legacy_controls
from granopt_v19.study import config as previous
from granopt_v19.study import fingerprint as original

from .elite import Archive, valid
from .graph import Graph, optimize, record
from .market import build, lift
from .market import tables as make_tables

RUN = OUT / "v20"
SETTINGS = ROOT / "v20.yaml"
ROOTS = {
    "plain": [0, 55, 85, 135],
    "value": [0, 55, 85],
    "safe": [0, 55, 170],
    "buy": [0, 55, 85],
    "trim": [0, 55, 85],
}
PRIOR = "plain-guard-135"
HISTORY = (
    CONTROLS
    + OLD
    + tuple(f"{v}-guard-{p}" for v, prices in ROOTS.items() for p in prices)
    + ("trim-slack-85",)
)


def config():
    return {**previous(), **yaml.safe_load(SETTINGS.read_text(encoding="utf8"))}


def fingerprint(seed):
    files = [
        SETTINGS,
        Path(__file__),
        *(Path(__file__).with_name(n + ".py") for n in ("market", "graph", "elite")),
    ]
    return sha256((original(seed) + "".join(digest(p) for p in files)).encode()).hexdigest()


def validate(seed):
    rec = read_json(RUN / str(seed) / "study.json")
    if rec["seed"] != seed or rec["revision"] != fingerprint(seed):
        raise ValueError("Stale study")
    return rec


def prepare_market(seed, mode, i, data, cfg, anchor):
    grid = previous()["search"]
    sets, params, train = calibration(seed, mode, i, data, grid)
    folds = []
    for case in CASES:
        with np.load(evidence_path(seed, mode, i, case)) as f:
            if not np.array_equal(f["ix"], train):
                raise ValueError("Misaligned training scenarios")
            folds.append(f["fold"])
    return build(sets, anchor, folds, cfg), sets, params, train


def baselines(sets, anchor, result):
    grid = previous()["search"]
    for v, prices in ROOTS.items():
        pairs = [(d, q.menu(v, anchor, grid)) for d, q in sets]
        book = old_book(pairs, anchor, v, len(sets[0][1].raw.table))
        for p in prices:
            variants = sweep(book, p / 1000, grid, False, True)
            result[f"{v}-guard-{p}"] = variants["guard"]
            if v == "trim" and p == 85:
                result["trim-slack-85"] = variants["slack"]


def optimize_profiles(market, result, cfg, seed):
    parents = {
        k: lift(result[k], market.k, len(previous()["search"]["bids"]))
        for k in HISTORY
        if k == ANCHOR or k not in CONTROLS + OLD
    }
    graph = Graph.make(market)
    for j, (kind, limits) in enumerate(cfg["profiles"].items()):
        extra = {}
        for price in cfg["prices"]:
            p = round(price * 1000)
            for method, w, partial in [
                ("count", False, False),
                ("risk", True, False),
                ("graph", True, True),
            ]:
                levels, steps = optimize(market, graph, cfg, limits, price, w, partial)
                key = f"{kind}-{method}-{p}"
                result[key] = record(market, levels, method, cfg, limits, price, steps, method)
                if w:
                    extra[key] = levels
        for method, initial in [("elite", parents), ("joint", {**parents, **extra})]:
            if not valid(market, np.stack(list(initial.values())), cfg, limits)[0].any():
                # No funded parents in this fold. Keep all validation requests and report
                # an infeasible no-exchange fallback. Release rejects any such final fit.
                for label in ["pool", "joint"] if method == "joint" else ["elite"]:
                    for price in cfg["prices"]:
                        result[f"{kind}-{label}-{round(price * 1000)}"] = record(
                            market,
                            np.zeros_like(market.base),
                            label,
                            cfg,
                            limits,
                            price,
                            source="no_funding",
                        )
                continue
            candidates = Archive(market, initial, cfg, limits)
            original = len(candidates.plans)

            def commit(label, candidates=candidates, limits=limits, original=original, kind=kind):
                for price in cfg["prices"]:
                    levels, src, origins = candidates.select(price)
                    entry = record(
                        market, levels, label, cfg, limits, price, source=src, parents=origins
                    )
                    entry.update(pool_start=original, pool_end=len(candidates.plans))
                    result[f"{kind}-{label}-{round(price * 1000)}"] = entry

            if method == "joint":
                commit("pool")
            candidates.evolve(np.random.default_rng([seed, 2001, j]))
            commit(method)


def policies(seed, mode, i, data, cfg):
    result, parent = legacy_controls(seed, mode, i)
    anchor = np.asarray(result[ANCHOR]["choices"])
    market, sets, params, train = prepare_market(seed, mode, i, data, cfg, anchor)
    baselines(sets, anchor, result)
    optimize_profiles(market, result, cfg, seed)
    return result, parent, params, train


def evaluate(seed, mode, cfg, data):
    n = len(data.task)
    seen = np.zeros(n, int)
    choices, stats = {}, {}
    for i in range(3):
        rules, _, params, train = policies(seed, mode, i, data, cfg)
        ix, raw, _, controls = evidence(seed, mode, i, "outer", data)
        if not np.array_equal(np.sort(np.r_[ix, train]), np.arange(n)):
            raise ValueError("Outer fold leakage")
        tables = make_tables(raw, params, rules[ANCHOR]["choices"], cfg, data.available.shape[1])
        seen[ix] += 1
        for tag, item in rules.items():
            if tag not in choices:
                choices[tag] = np.full(n, -1, int)
                stats[tag] = []
            choices[tag][ix] = route(tables, controls, item)
            stats[tag].append(item)
    if (seen != 1).any():
        raise ValueError("Incomplete outer predictions")
    rows = np.arange(n)
    ref = reference(data.available, data.ref)
    w = task_weights(data.task)
    source = choices[CONTROLS[0]]
    base = data.cost[rows, source]
    y = data.y[rows, ref]
    bill = data.cost[rows, ref].sum()
    out = []
    for tag, pred in choices.items():
        if (pred < 0).any() or not data.available[rows, pred].all():
            raise ValueError("Invalid choice")
        cost = data.cost[rows, pred]
        change = base - cost
        gain = 100 * (w @ (data.y[rows, pred] - y))
        items = stats[tag]
        method = "control" if tag in CONTROLS else tag.split("-")[1]
        out.append(
            {
                "mode": mode,
                "depth": float(np.mean([r.get("depth", 0) for r in items])),
                "searched": float(np.mean([r.get("searched", 0) for r in items])),
                "partial": float(np.mean([r.get("partial", 0) for r in items])),
                "fresh": float(np.mean([bool(r.get("parents")) for r in items])),
                "vs_prior_pp": float(
                    100 * (w @ (data.y[rows, pred] - data.y[rows, choices[PRIOR]]))
                ),
                "vs_prior_pct": float(
                    100 * (1 - cost.sum() / data.cost[rows, choices[PRIOR]].sum())
                ),
                "vs_anchor_pp": float(
                    100 * (w @ (data.y[rows, pred] - data.y[rows, choices[ANCHOR]]))
                ),
                "vs_anchor_pct": float(
                    100 * (1 - cost.sum() / data.cost[rows, choices[ANCHOR]].sum())
                ),
                "tag": tag,
                "variant": items[0]["variant"],
                "method": method,
                "gain_pp": float(gain),
                "accuracy_pct": float(100 * w @ data.y[rows, pred]),
                "hit": bool(gain >= 0),
                "cost_pct": 100 * float(cost.sum() / bill),
                "switch_pct": 100 * float(np.mean(pred != source)),
                "edit_gain_pp": float(100 * w @ (data.y[rows, pred] - data.y[rows, source])),
                "saving_pct": 100 * float(change.sum() / base.sum()),
                "meets_cost": bool(
                    100 * change.sum() / base.sum() >= items[0]["target_pct"] - 1e-10
                )
                if method != "control"
                else None,
                "released_pct": 100 * float(change.clip(min=0).sum() / base.sum()),
                "spent_pct": 100 * float((-change).clip(min=0).sum() / base.sum()),
                "inner_gain_pp": float(100 * np.mean([r.get("gain", [0])[0] for r in items]))
                if method != "control"
                else None,
                "feasible": float(np.mean([r["feasible"] for r in items])),
            }
        )
    return out


def study(seed):
    with threadpool_limits(limits=1):
        file = RUN / str(seed) / "study.json"
        stamp = fingerprint(seed)
        if file.exists() and read_json(file)["revision"] == stamp:
            print("Cached", seed, flush=True)
            return
        cfg = config()["search"]
        data = load_training(seed)
        scores = []
        for mode in MODES:
            scores.extend(evaluate(seed, mode, cfg, data))
            print("Validated", seed, mode, flush=True)
        full, parent, params, _ = policies(seed, "full", 0, data, cfg)
        write_json(
            file,
            {
                "seed": seed,
                "revision": stamp,
                "scores": scores,
                "full": full,
                "parent": parent.tolist(),
                "calibration": params.tolist(),
            },
        )
        print("Study", seed, len(full), flush=True)
