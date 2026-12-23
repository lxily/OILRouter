"""Nested assessment of configuration selection. Never uses the benchmark test split."""

import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from granopt.common import DATA, ROOT, digest, read_json, settings, write_json
from granopt.experiments import evaluate, ranked, solve_fold
from granopt.predictors import actions, folds
from granopt.router import refit

from .experiment import RUN, config, fit_family, revision, train_inputs
from .pareto import select

OUTER = 3
INNER = 3
FAMILIES = ("K0", "V2-K", "control", "V2", "V3", "V4-start", "V4", "V5-B", "V5-Q")


def fingerprint(seed):
    files = [Path(__file__), ROOT / "granopt/router.py"]
    return hashlib.sha256((revision(seed) + "".join(digest(p) for p in files)).encode()).hexdigest()


def reference(data):
    return actions(data.available, data.ref)[:, data.ref]


def evaluate_candidates(data, predictions):
    baseline = evaluate(data, reference(data))
    result = {}
    for key, ids in predictions.items():
        if (ids < 0).any():
            raise ValueError("Incomplete policy evaluation")
        score = evaluate(data, ids)
        result[key] = {
            **score,
            "delta": score["accuracy"] - baseline["accuracy"],
            "saving": 1 - score["total"] / baseline["total"],
        }
    return result


def tune(data, mat, z, seed, cfg):
    original = settings()
    old = {}
    new = {}
    diag = {}
    for a, b in folds(data.task, INNER, seed):
        fit, val = data.take(a), data.take(b)
        engine, logs = fit_family(fit, mat[a], z[a], cfg, seed)
        for tag, dec in engine.route(val.x, mat[b], z[b], val.available):
            if tag not in new:
                new[tag] = np.full(len(data.task), -1, np.int16)
                diag[tag] = []
            new[tag][b] = dec
            diag[tag].append(logs[tag])
        for method in ("A", "B"):
            for spec, dec, _ in solve_fold(fit, val, original, seed, method):
                if dec is not None:
                    if spec not in old:
                        old[spec] = np.full(len(data.task), -1, np.int16)
                    old[spec][b] = dec
    rows = [
        {"spec": vars(spec), "tag": spec.tag, "complete": True, **evaluate(data, dec)}
        for spec, dec in old.items()
        if (dec >= 0).all()
    ]
    options = [row["spec"] for row in ranked(rows, original["fallback_margins"])]
    scores = evaluate_candidates(data, new)
    for key, score in scores.items():
        score["logs"] = diag[key]
    choices = select(scores, cfg)
    for family in FAMILIES:
        candidates = {k: v for k, v in scores.items() if k.split("/")[0] == family}
        choices[family] = select(candidates, cfg)["balanced"]
    return options, choices


def assess(seed):
    with threadpool_limits(limits=1):
        token = fingerprint(seed)
        data, mat, z = train_inputs(seed)
        cfg = config()
        models = read_json(DATA / "models.json")
        dest = RUN / str(seed) / "nested"
        dest.mkdir(exist_ok=True, parents=True)
        outputs = {}
        trace = []
        t = perf_counter()
        # New outer folds, distinct from those used for development.
        for i, (a, b) in enumerate(folds(data.task, OUTER, seed + 31415)):
            file = dest / f"fold-{i}.json"
            saved = read_json(file) if file.exists() else {}
            if saved.get("token") != token:
                train = data.take(a)
                options, choices = tune(train, mat[a], z[a], seed, cfg)
                # Outer scores are first accessed in evaluate_candidates, after all choices.
                v1, spec, _, _ = refit(train, models, options, settings(), seed)
                engine, _ = fit_family(train, mat[a], z[a], cfg, seed)
                engine.policies = {k: engine.policies[k] for k in set(choices.values())}
                routed = dict(engine.route(data.x[b], mat[b], z[b], data.available[b]))
                pred = {k: routed[tag].tolist() for k, tag in choices.items()}
                pred["V1"] = v1.route_features(data.x[b], data.available[b]).tolist()
                saved = {
                    "token": token,
                    "tags": {**choices, "V1": spec.tag},
                    "pred": pred,
                    "rows": b.tolist(),
                }
                write_json(file, saved)
            if not np.array_equal(saved["rows"], b):
                raise ValueError("Invalid nested fold")
            trace.append(saved["tags"])
            for key, ids in saved["pred"].items():
                if key not in outputs:
                    outputs[key] = np.full(len(data.task), -1, np.int16)
                outputs[key][b] = ids
            print(
                f"Nested {seed} fold {i + 1}/{OUTER} done in {perf_counter() - t:.1f}s", flush=True
            )
        result = evaluate_candidates(data, outputs)
        write_json(
            dest / "metrics.json",
            {
                "token": token,
                "seed": seed,
                "outer": OUTER,
                "inner": INNER,
                "choices": trace,
                "metrics": result,
                "baseline": evaluate(data, reference(data)),
            },
        )
        print(
            f"Nested {seed} V1 {result['V1']['delta']:+.4f} V5 {result['balanced']['delta']:+.4f}",
            flush=True,
        )


if __name__ == "__main__":
    import os
    from concurrent.futures import ProcessPoolExecutor

    from granopt.common import SEEDS

    from .context import cache

    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[var] = "1"
    cache()
    with ProcessPoolExecutor(max_workers=config()["workers"]) as pool:
        list(pool.map(assess, SEEDS))
