"""Training-only cross-validation and deployment of feature-based routing rules."""

from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter

import numpy as np
import yaml
from threadpoolctl import threadpool_limits

from granopt.common import DATA, OUT, ROOT, digest, read_json, settings, write_json
from granopt.experiments import evaluate, experiment_id, load_training, partition
from granopt.predictors import actions, assign, folds

from .context import Gate, load_inputs
from .pareto import combinations
from .search import apply, catalog, estimates, make_menu, outcomes

RUN = OUT / "v5"
CONFIG = ROOT / "v5.yaml"


def config():
    return yaml.safe_load(CONFIG.read_text(encoding="utf8"))


def revision(seed):
    files = [
        CONFIG,
        *(ROOT / "granopt_v5" / f"{f}.py" for f in ("context", "search", "experiment", "pareto")),
    ]
    return sha256((experiment_id(seed) + "".join(digest(p) for p in files)).encode()).hexdigest()


def train_inputs(seed):
    train = load_training(seed)
    with np.load(DATA / str(seed) / "train.npz") as raw:
        ids = raw["rows"]
    mat, z = load_inputs(train.x, ids)
    return train, mat, z


def fit_family(train, mat, z, cfg, seed):
    gate = Gate.fit(mat, train.task, seed)
    groups = gate.assign(mat)
    centers = partition(train.x, cfg["fixed_k"], settings(), seed)
    kgroup = assign(train.x, centers)
    stats = outcomes(train)
    menu = make_menu(groups, len(gate.coef), z, stats, cfg, train.ref)
    policies, logs = {}, {}

    def add(family, beta, price, rules, diag):
        key = f"{family}/r{beta:g}/p{price:g}"
        policies[key] = rules
        logs[key] = dict(extra=int(sum(len(r[1]) for r in rules)), **diag)

    for result in catalog(menu, cfg, seed):
        add(*result)
    for result in combinations(menu, policies, cfg):
        add(*result)
    # Matched fixed K-Means baseline and its robust variant.
    est = [estimates(stats[0][kgroup == i], stats[1][kgroup == i]) for i in range(len(centers))]
    g, r, c = map(np.array, zip(*est))
    for beta in [0, *cfg["risks"]]:
        for p in cfg["prices"]:
            value = g - beta * r - p * c
            choice = np.where(value == value.max(axis=1, keepdims=True), c, np.inf).argmin(axis=1)
            choice[np.bincount(kgroup, minlength=len(centers)) == 0] = train.ref
            add("V2-K" if beta else "K0", beta, p, [[0, [], int(j)] for j in choice], {})
    return Engine(gate, centers, policies, train.ref), logs


@dataclass
class Engine:
    gate: Gate
    centers: np.ndarray
    policies: dict
    ref: int

    def route(self, x, mat, z, available):
        # Inference interface accepts neither identifiers nor outcomes.
        group = self.gate.assign(mat)
        kg = assign(x, self.centers)
        table = actions(available, self.ref)
        idx = np.arange(len(x))
        memo = {}
        for tag, rules in self.policies.items():
            token = str(rules)
            if token not in memo:
                if tag.split("/")[0] in ("V2-K", "K0"):
                    decisions = np.array([r[2] for r in rules])[kg]
                else:
                    decisions = apply(group, z, rules)
                memo[token] = table[idx, decisions]
            yield tag, memo[token]


def validate(seed):
    with threadpool_limits(limits=1):
        start = perf_counter()
        dest = RUN / str(seed)
        dest.mkdir(parents=True, exist_ok=True)
        target = dest / "validation.json"
        cfg = config()
        token = revision(seed)
        if target.exists() and read_json(target)["revision"] == token:
            print(f"{seed} verified cached validation", flush=True)
            return
        data, mat, z = train_inputs(seed)
        pred = {}
        timing = []
        logs = defaultdict(list)
        for i, (a, b) in enumerate(folds(data.task, settings()["outer_folds"], seed)):
            engine, diag = fit_family(data.take(a), mat[a], z[a], cfg, seed)
            gate_agreement = float(
                np.mean(np.unique(data.task[a])[engine.gate.assign(mat[b])] == data.task[b])
            )
            for tag, ids in engine.route(data.x[b], mat[b], z[b], data.available[b]):
                if tag not in pred:
                    pred[tag] = np.full(len(data.x), -1, np.int16)
                pred[tag][b] = ids
                logs[tag].append(diag[tag])
            timing.append(
                {"fold": i, "gate_accuracy": gate_agreement, "seconds": perf_counter() - start}
            )
            print(
                f"{seed} fold {i + 1}/5  gate {gate_agreement:.3f}  {len(pred)} candidates  {perf_counter() - start:.1f}s",
                flush=True,
            )
        ref = actions(data.available, data.ref)[:, data.ref]
        baseline = evaluate(data, ref)
        scores = {}
        for tag, decisions in pred.items():
            if np.any(decisions < 0):
                raise ValueError(f"Missing out-of-fold decisions for {tag}")
            score = evaluate(data, decisions)
            scores[tag] = dict(
                **score,
                delta=score["accuracy"] - baseline["accuracy"],
                saving=1 - score["total"] / baseline["total"],
                logs=logs[tag],
            )
        write_json(
            target,
            {
                "seed": seed,
                "revision": token,
                "baseline": baseline,
                "validation": scores,
                "progress": timing,
            },
        )
        print(f"{seed} validation done", flush=True)


def validated(seed):
    result = read_json(RUN / str(seed) / "validation.json")
    if result["revision"] != revision(seed) or result["seed"] != seed:
        raise ValueError("Training data or solver changed, revalidate")
    return result
