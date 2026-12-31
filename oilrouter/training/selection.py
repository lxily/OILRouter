"""Select price, call depth and policy family using paired training-fold outcomes."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.ndimage import uniform_filter1d
from threadpoolctl import threadpool_limits

from ..config import CONFIG, FRONTIER, Catalog
from ..data import task_weights
from ..model.prediction import load
from ..pareto import frontier, training_choices
from ..policy import schedule, validate_path
from ..storage import RUN, SEEDS, SIZE, digest, read_json, source_hashes, write_json
from . import learning, matching, search
from .backbone import OUTER
from .fit import sources


def evidence(seed, model):
    path = RUN / str(seed)
    if model["source"] != sources(seed) or model["folds"] != digest(path / "folds.npz"):
        raise ValueError("Fit or training data changed")
    return dict(
        model=digest(path / "model.json"),
        config=digest(CONFIG),
        frontier=digest(FRONTIER) if Catalog.load().profiles else None,
        source=source_hashes(
            "config.py",
            "training/selection.py",
            "training/learning.py",
            "policy.py",
            "pareto.py",
            "training/search.py",
            "search.py",
            "model/feedback.py",
            "model/ranking.py",
            "model/matching.py",
            "training/matching.py",
        ),
    )


def alternatives(cfg):
    """Candidate local deviations. No shift can turn an endpoint into a mixed policy."""
    n = len(cfg.rates)
    base = list(cfg.profiles).index(cfg.spec["adaptive"]["anchor"])
    same = np.arange(n)
    yield base, same
    for p in range(len(cfg.profiles)):
        for delta in sorted({0, -cfg.shift, cfg.shift}):
            if p == base and not delta:
                continue
            k = same.copy()
            k[1:-1] = np.clip(k[1:-1] + delta, 1, n - 2)
            yield p, k


def adapt(cfg, d, group, fold, ids, bills, regions):
    """Shrink local price and depth changes toward an anchor via paired validation."""
    n, rows = ids.shape[1:]
    opts = cfg.spec["adaptive"]
    menu = list(alternatives(cfg))
    anchor = menu[0][0]
    price = np.asarray([*cfg.rates[:-1], 0.0])[:, None]
    width = cfg.spec["grid"]["per_octave"] // 4
    weight = 100 * task_weights(d.task)
    choices = np.zeros((regions, n, 2), int)
    picked = np.full((n, rows), -1, np.int16)
    paid = np.zeros((n, rows))
    blocks = [-1, *np.unique(fold)]
    for g in range(regions):
        i = np.flatnonzero(group == g)
        initial = ids[anchor][:, i]
        cost = bills[anchor][:, i]
        scores = np.zeros((len(blocks), len(menu), n))
        for m, (p, k) in enumerate(menu[1:], 1):
            other = ids[p, k[:, None], i]
            gain = (d.y[i, other] - d.y[i, initial]) * weight[i]
            delta = (bills[p, k[:, None], i] - cost) * (SIZE / rows)
            paired = gain - price * delta
            paired[-1] = 0.0
            # Smooth over nearby prices per prompt before estimating uncertainty.
            paired[1:-1] = uniform_filter1d(paired[1:-1], 2 * width + 1, axis=0, mode="nearest")
            for b, held in enumerate(blocks):
                a = paired[:, fold[i] != held]
                scores[b, m] = a.sum(1) - opts["uncertainty"] * np.linalg.norm(a, axis=1)
        for b, held in enumerate(blocks):
            winner = np.where(scores[b].max(0) > 1.0e-10, scores[b].argmax(0), 0)
            p = np.array([m[0] for m in menu])[winner]
            k = np.stack([m[1] for m in menu])[winner, np.arange(n)]
            if held < 0:
                choices[g] = np.column_stack((p, k))
            else:
                test = i[fold[i] == held]
                pos = (p[:, None], k[:, None], test)
                picked[:, test], paid[:, test] = ids[pos], bills[pos]
    if (picked < 0).any():
        raise ValueError("Uncovered validation rows")
    return choices, picked, paid


def measures(d, chosen, paid):
    """Macro accuracy and estimated total expense at the benchmark workload size."""
    rows = np.arange(len(d.task))
    if (
        chosen.shape != paid.shape
        or chosen.shape[-1] != len(rows)
        or (chosen < 0).any()
        or not d.available[rows, chosen].all()
        or not np.isfinite(paid).all()
        or (paid + 1.0e-10 < d.cost[rows, chosen]).any()
    ):
        raise ValueError("Invalid training replay")
    accuracy = d.y[rows, chosen] @ (100 * task_weights(d.task))
    cost = paid.sum(-1) * SIZE / len(rows)
    return accuracy.tolist(), cost.tolist()


def paired_gaps(d, chosen):
    """OOF score minus the reference, in macro percentage points on common rows."""
    groups = np.unique(d.task)
    gap, variance = np.zeros((2, len(chosen)))
    for group in groups:
        rows = np.flatnonzero((d.task == group) & d.available[:, d.ref])
        if len(rows) < 2:
            raise ValueError("Insufficient paired observations for a training task")
        delta = d.y[rows, chosen[:, rows]] - d.y[rows, d.ref]
        gap += delta.mean(axis=1)
        variance += delta.var(axis=1, ddof=1) / len(rows)
    scale = 100 / len(groups)
    return scale * gap, scale * np.sqrt(variance)


def observations(cfg, d, chosen, paid):
    accuracy, usd = measures(d, chosen, paid)
    records = [dict(accuracy=a, usd=c) for a, c in zip(accuracy, usd, strict=True)]
    if cfg.spec.get("parity"):
        gap, se = paired_gaps(d, chosen)
        for row, value, error in zip(records, gap, se, strict=True):
            row.update(gap=float(value), se=float(error))
    return records


def select_frontier(cfg, d, data, model):
    shape = (len(cfg.profiles), len(cfg.rates), len(d.task))
    ids, bills = np.full(shape, -1, np.int16), np.zeros(shape)
    group, fold = data["group"], data["fold"]
    regions = len(model["trees"])
    for f in range(OUTER):
        i = np.flatnonzero(fold == f)
        inputs = [data[k][i] for k in ("neutral", "cautious", "cost", "valid", "group")]
        for j, profile in enumerate(cfg.profiles.values()):
            plan = schedule(cfg, profile, *inputs, model["distributions"][f])
            picked, paid = validate_path(
                profile, plan, data["observed"][i], data["links"][i], d.cost[i]
            )
            ids[j][:, i], bills[j][:, i] = picked, paid
    choices, selected, price = adapt(cfg, d, group, fold, ids, bills, regions)

    # The pure cost endpoint is identical across all profiles.
    def flatten(basic, adaptive):
        return np.concatenate([*basic[:, :-1], adaptive[:-1], basic[0, -1:]])

    records = observations(cfg, d, flatten(ids, selected), flatten(bills, price))
    feedback = None
    if cfg.search:
        feedback, heads = search.fit(
            model["source"]["seed"],
            d,
            data,
            model,
            use_ranker=any(p.rerank for p in cfg.search.values()),
        )
        if any(p.matching for p in cfg.search.values()):
            matching.fit(d, data, model, feedback, heads)
        for profile in cfg.search.values():
            actions = search.evaluate(d, data, model, profile, profile.grid(cfg.rates), heads)
            records.extend(observations(cfg, d, *actions))
    names = list(cfg.points)
    validation = dict(zip(names, records, strict=True))
    keep = frontier([r["accuracy"] for r in records], [r["usd"] for r in records])
    return dict(
        feedback=feedback,
        choices=choices.tolist(),
        presets=training_choices(cfg, validation),
        frontier=[names[i] for i in keep],
        validation=validation,
    )


def select(cfg, d, data, model):
    result = dict(choices=[], feedback=None, validation={}, presets={}, frontier=[])
    if "learned" in cfg.spec:
        result["learned"] = learning.fit(d, data, model, cfg.spec["learned"])
    if cfg.profiles:
        result.update(select_frontier(cfg, d, data, model))
    return result


def learn(seed):
    with threadpool_limits(1):
        path = RUN / str(seed)
        model = read_json(path / "model.json")
        stamp = evidence(seed, model)
        cfg = Catalog.load()
        _, d, _ = load(seed)
        with np.load(path / "folds.npz") as z:
            policy = select(cfg, d, dict(z), model)
        if stamp != evidence(seed, model):
            raise ValueError("Training state changed")
        write_json(path / "policy.json", dict(seed=seed, source=stamp, **policy))
        print(
            "Selected",
            seed,
            len(policy["frontier"]),
            "training points",
            policy.get("learned", {}).get("selected", policy["presets"]),
            flush=True,
        )


def train(workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(learn, SEEDS))
