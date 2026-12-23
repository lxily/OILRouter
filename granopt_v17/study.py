"""Compare budget-allocation policies on outer training folds only."""

from hashlib import sha256
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from granopt.common import digest, read_json, write_json
from granopt.data import reference, task_weights
from granopt.experiments import load_training
from granopt_v8.prepare import MODES
from granopt_v16.prepare import CASES

from .banks import bank_path, read, revision
from .exchange import Ledger
from .offers import apply_policy
from .prepare import CONTROLS, RUN, config
from .search import optimize


def fingerprint(seed):
    files = [Path(__file__), *(Path(__file__).with_name(n + ".py") for n in ("exchange", "search"))]
    return sha256((revision(seed) + "".join(digest(p) for p in files)).encode()).hexdigest()


def validate(seed):
    rec = read_json(RUN / str(seed) / "study.json")
    if rec["seed"] != seed or rec["revision"] != fingerprint(seed):
        raise ValueError("Stale study")
    return rec


def policies(f, cfg, seed):
    result = {
        name: {"variant": "control", "choices": [i], "feasible": True}
        for i, name in enumerate(CONTROLS)
    }
    for variant in cfg["variants"]:
        a, b = (read(f, c, variant) for c in CASES)
        ledger = Ledger(a, b)
        candidates = optimize(a, b, cfg, seed)
        # Price-only controls have no funding constraint.
        for j, rate in enumerate(cfg["rates"]):
            ids = np.tile([j + 1, len(cfg["rates"]) - j], ledger.d // 2).astype(np.int16)
            item = ledger.assess(ids[None]).record(0, 0, False)
            item.update(target_pct=None, feasible=True)
            candidates[f"rate-{round(1000 * rate)}"] = item
        for tag, item in candidates.items():
            result[f"{variant}-{tag}"] = dict(variant=variant, **item)
    return result


def route(tables, controls, item):
    if item["variant"] == "control":
        return controls[item["choices"][0]]
    table, block = tables[item["variant"]]
    return apply_policy(table, block, item["choices"])


def evaluate(seed, mode, cfg, data):
    n = len(data.task)
    seen = np.zeros(n, int)
    choices, stats = {}, {}
    for i in range(3):
        with np.load(bank_path(seed, mode, i)) as f:
            rules = policies(f, cfg, seed)
            ix, controls = f["ix"], f["controls"]
            tables = {v: (f[v + "_table"], f[v + "_block"]) for v in cfg["variants"]}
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
        with np.load(bank_path(seed, "full", 0)) as f:
            full = policies(f, cfg, seed)
            parent = f["parent"].tolist()
        write_json(
            file,
            {"seed": seed, "revision": stamp, "scores": scores, "full": full, "parent": parent},
        )
        print("Study", seed, len(full), flush=True)
