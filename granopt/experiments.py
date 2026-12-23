"""Outer validation is entirely within each official training split."""

import hashlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import partial
from time import perf_counter

import numpy as np
from sklearn import __version__ as sklearn_version
from threadpoolctl import threadpool_limits

from .common import DATA, LOCAL, OUT, digest, read_json, settings, write_json
from .data import Training
from .features import features
from .optimization import EPS, build_instance, exact, vnd
from .predictors import Partitioner, Predictor, actions, assign, cross_fit, folds


@dataclass(frozen=True)
class Spec:
    exp: str
    k: int = 0
    margin: float = 0.0
    penalty: float = 0.0

    @property
    def method(self):
        return "B" if self.exp in ("E5", "E6", "E7") else "A"

    @property
    def solver(self):
        return {"E3": "milp", "E4": "vnd", "E6": "milp", "E7": "vnd"}.get(self.exp)

    @property
    def tag(self):
        return f"{self.exp}-k{self.k}-d{self.margin:g}-p{self.penalty:g}"


def load_training(seed):
    models = read_json(DATA / "models.json")
    with np.load(DATA / str(seed) / "train.npz") as t:
        return Training(
            features()[t["rows"]],
            t["task"],
            t["y"],
            t["cost"],
            t["available"],
            models.index("gpt-5"),
        )


def experiment_id(seed):
    paths = [DATA / str(seed) / "train.npz", DATA / "models.json", DATA / "features.json"]
    from .common import ROOT

    paths += [ROOT / "config.yaml", ROOT / "uv.lock"]
    paths += [
        ROOT / "granopt" / f"{module}.py"
        for module in ("experiments", "optimization", "predictors", "features", "data")
    ]
    return hashlib.sha256("".join(digest(p) for p in paths).encode()).hexdigest()


def partition(x, k, cfg, seed):
    # This cache depends on the exact fit rows in their original order.
    token = hashlib.sha256(x.tobytes()).hexdigest()
    path = (
        LOCAL / "centers" / str(seed) / f"{token}-{k}-{cfg['kmeans_n_init']}-{sklearn_version}.npy"
    )
    if path.exists():
        return np.load(path)
    centers = Partitioner(k, seed, cfg["kmeans_n_init"]).fit(x).centers
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, centers)
    return centers


def evaluate(train, decisions):
    idx = np.arange(len(train.x)), decisions
    if not train.available[idx].all():
        raise ValueError("Ineligible validation decision")
    y = train.y[idx]
    by_task = {str(task): float(y[train.task == task].mean()) for task in np.unique(train.task)}
    return {
        "accuracy": float(np.mean(list(by_task.values()))),
        "total": float(train.cost[idx].sum()),
        "by_task": by_task,
    }


def action_tables(train, held, cfg, seed, method):
    if method == "A":
        return actions(train.available, train.ref), actions(held.available, held.ref)
    predicted = cross_fit(train, cfg, seed)
    model = Predictor.fit(train, cfg["ridge_alpha"])
    validation = model.actions(held.x, held.available, cfg["penalties"])
    return actions(train.available, train.ref, predicted), actions(
        held.available, train.ref, validation
    )


def solve_fold(train, held, cfg, seed, method):
    a, b = action_tables(train, held, cfg, seed, method)
    m = train.available.shape[1]
    if method == "A":
        yield Spec("E0"), b[:, train.ref], {}
    else:
        for j, p in enumerate(cfg["penalties"]):
            yield Spec("E5", penalty=p), b[:, m + j], {}
    for k in cfg["clusters"]:
        centers = partition(train.x, k, cfg, seed)
        inst = build_instance(train, assign(train.x, centers), a, k)
        cluster = assign(held.x, centers)

        def apply(s, cluster=cluster):
            return b[np.arange(len(b)), s[cluster]]

        if method == "A":
            yield Spec("E1", k), apply(inst.best_quality()), {}
            for p in cfg["penalties"][1:]:
                denom = max(EPS, inst.cost[:, train.ref].sum())
                values = inst.quality - p * inst.cost / denom
                s = np.where(inst.allowed, values, -np.inf).argmax(axis=1)
                yield Spec("E2", k, penalty=p), apply(s), {}
        for margin in cfg["margins"] + cfg.get("fallback_margins", []):
            floor = inst.baseline + margin
            milp = exact(inst, floor, cfg["time_limit"])
            heuristic = vnd(inst, floor, cfg["time_limit"])
            pair = ("E3", "E4") if method == "A" else ("E6", "E7")
            for exp, sol in zip(pair, (milp, heuristic)):
                info = {
                    "status": sol.status,
                    "seconds": sol.elapsed,
                    "steps": sol.steps,
                    "lower_bound": milp.lower_bound,
                    "mip_gap": milp.gap,
                    "train_floor": floor,
                }
                if sol.choices is not None:
                    q, cost = inst.totals(sol.choices)
                    info.update(
                        train_accuracy=q,
                        train_total=cost,
                        adaptive_clusters=int((sol.choices >= m).sum()),
                    )
                    if milp.lower_bound is not None:
                        info["relative_to_bound"] = (cost - milp.lower_bound) / max(
                            EPS, abs(milp.lower_bound)
                        )
                yield (
                    Spec(exp, k, margin),
                    None if sol.choices is None else apply(sol.choices),
                    info,
                )


def validate_data(data, cfg, seed, method):
    decisions, logs = {}, defaultdict(list)
    started = perf_counter()
    for i, (fit, val) in enumerate(folds(data.task, cfg["outer_folds"], seed)):
        for spec, selected, info in solve_fold(data.take(fit), data.take(val), cfg, seed, method):
            logs[spec].append(dict(fold=i, **info))
            if selected is not None:
                if spec not in decisions:
                    decisions[spec] = np.full(len(data.x), -1, dtype=np.int32)
                decisions[spec][val] = selected
        print(
            f"{seed} {method} fold {i + 1}/{cfg['outer_folds']} {perf_counter() - started:.1f}s",
            flush=True,
        )
    rows = []
    for spec, entries in logs.items():
        complete = spec in decisions and bool((decisions[spec] >= 0).all())
        score = evaluate(data, decisions[spec]) if complete else {}
        rows.append(
            dict(spec=asdict(spec), tag=spec.tag, complete=complete, folds=entries, **score)
        )
    return rows


def validate_seed(seed, method):
    with threadpool_limits(limits=1):
        path = OUT / str(seed) / f"validation-{method}.json"
        tag = experiment_id(seed)
        if path.exists() and read_json(path)["id"] == tag:
            print(f"{seed} {method}: validation cached", flush=True)
            return
        result = validate_data(load_training(seed), settings(), seed, method)
        write_json(path, {"seed": seed, "id": tag, "method": method, "rows": result})


def validate(seeds, method):
    workers = min(settings()["workers"], len(seeds))
    if workers == 1:
        for seed in seeds:
            validate_seed(seed, method)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            list(pool.map(partial(validate_seed, method=method), seeds))


def ranked(rows, fallback_margins=()):
    ref = next(r for r in rows if r["spec"]["exp"] == "E0")
    allowed = [
        r
        for r in rows
        if r["spec"]["exp"] in ("E3", "E4", "E6", "E7")
        and r["complete"]
        and r["accuracy"] + EPS >= ref["accuracy"]
    ]
    primary = [r for r in allowed if r["spec"]["margin"] not in fallback_margins]
    allowed = primary or allowed
    allowed.sort(
        key=lambda r: (
            r["total"],
            -r["accuracy"],
            Spec(**r["spec"]).method,
            r["spec"]["k"],
            r["tag"],
        )
    )
    return allowed + [ref]


def validated_rows(seed):
    tag = experiment_id(seed)
    rows = []
    for method in ("A", "B"):
        result = read_json(OUT / str(seed) / f"validation-{method}.json")
        if result["id"] != tag or result["seed"] != seed:
            raise ValueError("Stale validation. Rerun validate.")
        rows.extend(result["rows"])
    return rows


def select(seeds):
    for seed in seeds:
        options = ranked(validated_rows(seed), settings().get("fallback_margins", []))
        write_json(
            OUT / str(seed) / "selection.json",
            {"id": experiment_id(seed), "seed": seed, "options": [r["spec"] for r in options]},
        )
        print(f"{seed}: {options[0]['tag']}, internal macro={options[0]['accuracy']:.4f}")
