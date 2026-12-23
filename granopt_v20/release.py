"""Freeze all targets before any test decisions, then validate one combined export."""

import csv
import json
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
from threadpoolctl import threadpool_limits

from granopt.common import (
    ARCHIVE_HASH,
    DATA,
    DIST,
    ENCODER,
    OUT,
    ROOT,
    SEEDS,
    SNAPSHOT,
    UPSTREAM,
    digest,
    read_json,
    settings,
    write_json,
)
from granopt.features import encode_prompts, features
from granopt.submission import HEADER, inputs
from granopt_v5.context import design, load_inputs, text_features
from granopt_v5.experiment import train_inputs
from granopt_v5.release import save_csv, source_hashes, verify
from granopt_v6.bank import recipes
from granopt_v8.engine import Engine, train
from granopt_v16.models import Learner
from granopt_v17.prepare import predict
from granopt_v17.study import route
from granopt_v19.pricing import offers

from .market import tables as make_tables
from .study import ANCHOR, RUN, config, validate

DEST = DIST / "v20"
# Common preset list. Relearn policies independently inside each training split.
PORTFOLIO = {
    tag: tag
    for tag in (
        "guard-115",
        "directed-forecast-2",
        "plain-guard-135",
        "buy-guard-0",
        "value-guard-55",
        "steady-count-85",
        "steady-risk-85",
        "steady-graph-85",
        "steady-pool-85",
        "steady-elite-85",
        "steady-joint-85",
        "middle-count-135",
        "middle-risk-135",
        "middle-graph-135",
        "middle-pool-135",
        "middle-elite-135",
        "middle-joint-135",
        "push-count-85",
        "push-risk-85",
        "push-graph-85",
        "push-pool-85",
        "push-elite-85",
        "push-joint-85",
        "wide-count-155",
        "wide-risk-155",
        "wide-graph-155",
        "wide-pool-155",
        "wide-elite-155",
        "wide-joint-155",
        "wide-count-85",
        "wide-risk-85",
        "wide-graph-85",
        "wide-pool-85",
        "wide-elite-85",
        "wide-joint-85",
        "wide-elite-115",
        "push-elite-100",
        "wide-joint-220",
        "wide-graph-220",
        "wide-pool-220",
    )
}
DEFAULT = "wide-elite-155"
V19_MODULES = ("__init__", "pricing", "study", "search", "ledger")
V17_MODULES = ("__init__", "offers", "prepare", "banks", "exchange", "search", "study")
V16_MODULES = ("__init__", "models", "selector", "banks", "prepare")
V8_MODULES = ("__init__", "engine", "facility", "prepare")
MODULES = (
    "__init__",
    "__main__",
    "market",
    "graph",
    "elite",
    "study",
    "release",
    "report",
)
V7_MODULES = ("__init__", "semantics", "prepare", "hybrid")
DEPENDENCIES = ("__init__", "bank", "evolution")


def fingerprints(seed):
    folder = RUN / str(seed)
    sources = [
        "v6.yaml",
        "v7.yaml",
        "v8.yaml",
        "v20.yaml",
        "v19.yaml",
        *(f"granopt_v19/{n}.py" for n in V19_MODULES),
        "v17.yaml",
        *(f"granopt_v17/{n}.py" for n in V17_MODULES),
        "v16.yaml",
        *(f"granopt_v16/{n}.py" for n in V16_MODULES),
        "granopt_v5/nested.py",
        *(f"granopt_v6/{n}.py" for n in DEPENDENCIES),
        *(f"granopt_v7/{n}.py" for n in V7_MODULES),
        *(f"granopt_v8/{n}.py" for n in V8_MODULES),
        *(f"granopt_v20/{n}.py" for n in MODULES),
    ]
    return {
        "source": {**source_hashes(), **{p: digest(ROOT / p) for p in sources}},
        "split": read_json(OUT / "audit.json")["seeds"][str(seed)]["split_hash"],
        "features": digest(DATA / "features.json"),
        "models": digest(DATA / "models.json"),
        "inference": {n: digest(DATA / str(seed) / n) for n in ("queries.npz", "join.json")},
        "files": {
            n: digest(folder / n)
            for n in ("study.json", "policy.json", "weights.npz", "allocations.json")
        },
    }


def freeze(seed):
    with threadpool_limits(limits=1):
        folder = RUN / str(seed)
        record = validate(seed)
        full = record["full"]
        rules = {
            name: {k: full[tag][k] for k in ("variant", "choices")}
            for name, tag in PORTFOLIO.items()
        }
        if not all(full[k]["feasible"] for k in PORTFOLIO.values()):
            raise ValueError("Review infeasible budget in preset list")
        data, mat, z = train_inputs(seed)
        engine, ids, _ = train(data, mat, z, config()["semantic"], seed)
        np.savez(folder / "weights.npz", **engine.arrays(), **Learner.fit(data, z).arrays())
        names = np.unique(data.task)
        write_json(
            folder / "allocations.json",
            {
                family: {str(t): int(np.sum(data.task[v] == t)) for t in names}
                for family, v in ids.items()
            },
        )
        write_json(
            folder / "policy.json",
            {
                "models": read_json(DATA / "models.json"),
                "rules": rules,
                "selection": PORTFOLIO,
                "parent": record["parent"],
                "anchor": full[ANCHOR]["choices"],
                "calibration": record["calibration"],
            },
        )
        write_json(
            folder / "frozen.json",
            {"seed": seed, "selection": PORTFOLIO, "hashes": fingerprints(seed)},
        )
        print(f"Frozen {seed} · {len(rules)} settings", flush=True)


def check_frozen(seed):
    meta = read_json(RUN / str(seed) / "frozen.json")
    if meta != {"seed": seed, "selection": PORTFOLIO, "hashes": fingerprints(seed)}:
        raise ValueError("Modified frozen inputs or code")
    return meta


class Router:
    def __init__(self, seed):
        meta = check_frozen(seed)
        folder = RUN / str(seed)
        pack = read_json(folder / "policy.json")
        self.models = pack["models"]
        self.selection = meta["selection"]
        self.rules = pack["rules"]
        self.parent = pack["parent"]
        self.cfg = config()["search"]
        self.anchor = pack["anchor"]
        self.calibration = np.asarray(pack["calibration"])
        if (
            self.selection != pack["selection"]
            or self.models != read_json(DATA / "models.json")
            or self.rules.keys() != self.selection.keys()
        ):
            raise ValueError("Policy metadata mismatch")
        with np.load(folder / "weights.npz") as w:
            self.engine = Engine.load(w, config()["semantic"])
            self.learner = Learner.load(w)

    def batch(self, x, mat, z, available):
        if not available.any(axis=1).all():
            raise ValueError("No eligible model")
        groups, parts, _ = self.engine.infer(x, mat, z)
        ref = self.models.index("gpt-5")
        parts = parts["metric"]
        controls, old, revised = predict(
            self.learner, x, z, parts, groups, self.parent, available, ref, recipes()
        )
        sets = offers(parts, groups, self.parent, controls, old, revised, available)
        tables = make_tables(sets, self.calibration, self.anchor, self.cfg, len(self.models))
        return {name: route(tables, controls, item) for name, item in self.rules.items()}

    def route(self, prompt, candidates, setting=DEFAULT):
        allowed = np.isin(self.models, list(candidates))[None, :]
        if not allowed.any():
            raise ValueError("No eligible model")
        with threadpool_limits(limits=1):
            x = encode_prompts([prompt], settings())
            mat, z = design(x, *text_features([prompt]))
            return self.models[self.batch(x, mat, z, allowed)[setting][0]]


def export(seeds=SEEDS):
    for seed in seeds:
        check_frozen(seed)
    with threadpool_limits(limits=1):
        x = features()
        for seed in seeds:
            folder = RUN / str(seed)
            router = Router(seed)
            idx, available = inputs(seed)
            mat, z = load_inputs(x[idx], idx)
            pred = router.batch(x[idx], mat, z, available)
            # Only here does the runner join benchmark IDs, outside the prediction API.
            keys = read_json(DATA / str(seed) / "join.json")
            if len(keys) != 3738:
                raise ValueError("Unexpected official test split size")
            rows = []
            for name in router.selection:
                rows.extend(
                    [
                        [str(seed), d, str(i), router.models[m], split, name]
                        for (d, split, i), m in zip(keys, pred[name], strict=True)
                    ]
                )
            verify(rows, seed, router.selection, keys, available, router.models)
            path = folder / "decisions.csv"
            save_csv(path, rows)
            write_json(
                folder / "export.json",
                {"frozen": digest(folder / "frozen.json"), "csv": digest(path)},
            )
            print(f"{seed} · {len(rows)} verified decisions", flush=True)


def package():
    DEST.mkdir(parents=True, exist_ok=True)
    choices = {}
    all_rows = []
    names = None
    for seed in SEEDS:
        meta = check_frozen(seed)
        folder = RUN / str(seed)
        path = folder / "decisions.csv"
        if read_json(folder / "export.json") != {
            "frozen": digest(folder / "frozen.json"),
            "csv": digest(path),
        }:
            raise ValueError("Stale or edited decisions")
        if names is None:
            names = list(meta["selection"])
        if names != list(meta["selection"]):
            raise ValueError("Setting mismatch across seeds")
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.reader(stream)
            if next(reader) != HEADER:
                raise ValueError("CSV header mismatch")
            rows = list(reader)
        verify(
            rows,
            seed,
            names,
            read_json(DATA / str(seed) / "join.json"),
            inputs(seed)[1],
            read_json(DATA / "models.json"),
        )
        choices[seed] = meta
        all_rows.extend(rows)
    csvpath = DEST / "decisions.csv"
    save_csv(csvpath, all_rows)
    manifest = {
        "track": "Performance-Cost",
        "version": "GranOpt-Router V20",
        "data": SNAPSHOT,
        "archive_sha256": ARCHIVE_HASH,
        "upstream": UPSTREAM,
        "encoder": ENCODER,
        "seeds": choices,
        "train_ratio": 0.7,
        "decisions_sha256": digest(csvpath),
        "configurations": names,
        "rows": len(all_rows),
    }
    files = ["pyproject.toml", "uv.lock", "config.yaml", "v5.yaml"]
    files += [
        f"granopt/{name}.py"
        for name in (
            "__init__",
            "__main__",
            "assets",
            "common",
            "data",
            "download",
            "experiments",
            "features",
            "optimization",
            "predictors",
            "report",
            "router",
            "submission",
        )
    ]
    files += [
        f"granopt_v5/{name}.py"
        for name in (
            "__init__",
            "__main__",
            "context",
            "experiment",
            "search",
            "pareto",
            "nested",
            "report",
            "release",
        )
    ]
    files += ["v6.yaml", *(f"granopt_v6/{name}.py" for name in DEPENDENCIES)]
    files += ["v7.yaml", *(f"granopt_v7/{name}.py" for name in V7_MODULES)]
    files += ["v8.yaml", *(f"granopt_v8/{name}.py" for name in V8_MODULES)]
    files += ["v16.yaml", *(f"granopt_v16/{name}.py" for name in V16_MODULES)]
    files += ["v17.yaml", *(f"granopt_v17/{name}.py" for name in V17_MODULES)]
    files += ["v19.yaml", *(f"granopt_v19/{name}.py" for name in V19_MODULES)]
    files += ["v20.yaml", *(f"granopt_v20/{name}.py" for name in MODULES)]
    zipfile = DEST / "submission.zip"
    docs = ROOT / "README_V20.md"
    with ZipFile(zipfile, "w", compression=ZIP_DEFLATED) as z:
        for name in sorted(files):
            z.writestr(ZipInfo(name), (ROOT / name).read_bytes(), compress_type=ZIP_DEFLATED)
        z.writestr(
            ZipInfo("README.md"),
            (docs if docs.exists() else ROOT / "README.md").read_bytes(),
            compress_type=ZIP_DEFLATED,
        )
        z.writestr(
            ZipInfo("manifest.json"),
            json.dumps(manifest, indent=2, sort_keys=True),
            compress_type=ZIP_DEFLATED,
        )
        z.writestr(
            ZipInfo("results/decisions.csv"), csvpath.read_bytes(), compress_type=ZIP_DEFLATED
        )
    with ZipFile(zipfile) as z:
        if z.testzip() or set(z.namelist()) != set(
            files + ["README.md", "manifest.json", "results/decisions.csv"]
        ):
            raise ValueError("Submission ZIP validation failed")
    sha = digest(zipfile)
    (DEST / "SHA256SUMS").write_text(sha + "  submission.zip\n", encoding="utf8")
    (DEST / "issue.md").write_text(
        f"""# [Leaderboard] GranOpt-Router V20 · Performance–Cost

## Evaluation track
Performance–Cost

## Results package URL
<add a public versioned direct download URL>

SHA-256 `{sha}`

## Router and adaptor
See README.md, granopt_v20/release.py and granopt/data.py in the ZIP.

## Method
A supervised prompt classifier and score and cost predictors are fitted to the training split.
V20 uses cross-fitted substitution losses, a conflict graph of overlapping regional policies and crossover of non-dominated parents with a budget repair step. Each request selects one eligible model. All {len(names)} settings cover all five seeds. See README.md for public evaluation history and source-key collisions.

Paper link (if available) — <add a link or omit>
""",
        encoding="utf8",
    )
    print(f"{len(all_rows)} rows · {len(names)} settings · {zipfile} · {sha}")
