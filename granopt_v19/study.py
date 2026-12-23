"""Fit upgrade calibration on training predictions, then evaluate untouched outer folds."""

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
from granopt_v17.banks import bank_path, read, revision
from granopt_v17.prepare import CONTROLS, evidence_path
from granopt_v17.prepare import config as previous
from granopt_v17.search import optimize as legacy
from granopt_v17.study import route

from .ledger import build
from .pricing import Repricing, crossfit, estimate, offers
from .pricing import tables as make_tables
from .search import search

RUN = OUT / "v19"
SETTINGS = ROOT / "v19.yaml"
ANCHOR = "directed-forecast-2"
OLD = (ANCHOR, "directed-swap-2", "margin-chain-2")


def config():
    return {**previous(), **yaml.safe_load(SETTINGS.read_text(encoding="utf8"))}


def fingerprint(seed):
    files = [
        SETTINGS,
        Path(__file__),
        *(Path(__file__).with_name(n + ".py") for n in ("pricing", "ledger", "search")),
        *(ROOT / "granopt_v17" / (n + ".py") for n in ("exchange", "search", "study")),
    ]
    return sha256((revision(seed) + "".join(digest(p) for p in files)).encode()).hexdigest()


def validate(seed):
    rec = read_json(RUN / str(seed) / "study.json")
    if rec["seed"] != seed or rec["revision"] != fingerprint(seed):
        raise ValueError("Stale study")
    return rec


def legacy_controls(seed, mode, i):
    result = {
        name: {"variant": "control", "choices": [j], "feasible": True}
        for j, name in enumerate(CONTROLS)
    }
    settings = {**previous()["search"], "savings_pct": [2]}
    with np.load(bank_path(seed, mode, i)) as f:
        for v in ("directed", "margin"):
            a, b = (read(f, c, v) for c in CASES)
            old = legacy(a, b, settings, seed)
            for name in OLD:
                if name.startswith(v + "-"):
                    result[name] = dict(variant=v, **old[name.split("-", 1)[1]])
        return result, f["parent"]


def evidence(seed, mode, i, case, data):
    with np.load(evidence_path(seed, mode, i, case)) as f:
        ix = f["ix"]
        raw = offers(
            f["parts"],
            f["groups"],
            f["parent"],
            f["controls"],
            f["old"],
            f["revised"],
            data.available[ix],
        )
        fold = None if case == "outer" else f["fold"]
        return ix, raw, fold, f["controls"]


def calibration(seed, mode, i, data, cfg):
    train = None
    sets = []
    params = []
    for case in CASES:
        ix, raw, fold, _ = evidence(seed, mode, i, case, data)
        part = data.take(ix)
        quote = raw["directed"]
        if sets and not np.array_equal(ix, train):
            raise ValueError("Unaligned training data")
        train = ix
        stats = crossfit(quote, part, fold, cfg["prior"])
        sets.append((part, Repricing.make(quote, stats)))
        params.append(estimate(quote, part, np.arange(len(ix)), cfg["prior"]))
    return sets, np.mean(params, axis=0), train


def policies(seed, mode, i, data, cfg):
    result, parent = legacy_controls(seed, mode, i)
    anchor = np.asarray(result[ANCHOR]["choices"])
    sets, params, train = calibration(seed, mode, i, data, cfg)
    for v in cfg["variants"]:
        pairs = [(d, z.menu(v, anchor, cfg)) for d, z in sets]
        book = build(pairs, anchor, v, len(sets[0][1].raw.table))
        np.testing.assert_allclose(
            book.start[:, 0],
            np.asarray(result[ANCHOR]["released"]) - result[ANCHOR]["spent"],
            atol=1e-10,
        )
        for price in cfg["prices"]:
            for method, r in search(book, price, cfg).items():
                result[f"{v}-{method}-{round(price * 1000)}"] = r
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
                "below_floor": float(np.mean([r.get("below_floor", False) for r in items])),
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
